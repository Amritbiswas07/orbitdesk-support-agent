"""Two-stage retrieval with a deterministic policy layer on top.

    dense recall (bi-encoder, top-12)
        → cross-encoder rerank (top-5)
            → policy re-scoring (KB precedence, superseded demotion)

The policy layer is plain arithmetic, not a prompt. The rules it enforces come
straight from the supplied material:

* KB-001 "Source Priority" — current documents outrank resolved cases.
* README — a `superseded` case may surface, but its resolution must never be
  presented as current guidance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .config import SETTINGS
from .corpus import Chunk, load_corpus
from .runtime import Runtime
from .state import Evidence

log = logging.getLogger("orbitdesk.retrieval")


@dataclass
class RetrievalResult:
    evidence: list[Evidence]
    superseded_hits: list[Evidence]
    best_score: float

    @property
    def is_empty(self) -> bool:
        return not self.evidence


class Retriever:
    """Embeds the corpus once, then serves queries.

    The index is built eagerly on construction (16 KB documents → ~60 chunks,
    well under a second on CPU) rather than cached to disk; a stale cache is a
    worse failure mode than a sub-second rebuild at this corpus size.
    """

    def __init__(self, runtime: Runtime, chunks: list[Chunk] | None = None) -> None:
        self.runtime = runtime
        self.chunks = chunks if chunks is not None else load_corpus()
        self.matrix = runtime.embed([c.text for c in self.chunks])
        log.info("indexed %d chunks (dim=%d)", len(self.chunks), self.matrix.shape[1])

    # -- stage 1 ------------------------------------------------------------ #

    def _dense_candidates(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        query_vec = self.runtime.embed([query])[0]
        sims = self.matrix @ query_vec  # both sides are L2-normalised → cosine
        order = np.argsort(-sims)[:top_k]
        return [(self.chunks[i], float(sims[i])) for i in order]

    # -- stages 2 and 3 ----------------------------------------------------- #

    def retrieve(self, query: str, top_n: int | None = None) -> RetrievalResult:
        top_n = top_n or SETTINGS.rerank_top_n
        candidates = self._dense_candidates(query, SETTINGS.dense_top_k)
        if not candidates:
            return RetrievalResult([], [], float("-inf"))

        rerank_scores = self.runtime.rerank(query, [c.text for c, _ in candidates])

        scored: list[Evidence] = []
        for (chunk, dense), rerank in zip(candidates, rerank_scores):
            final = rerank
            if chunk.kind == "knowledge_base":
                final += SETTINGS.kb_precedence_bonus
            if chunk.status == "superseded":
                final -= SETTINGS.superseded_penalty
            scored.append(
                chunk.to_evidence(dense_score=dense, rerank_score=rerank, final_score=final)
            )

        scored.sort(key=lambda e: e.final_score, reverse=True)

        # Superseded material is pulled out of the citable set entirely. It is
        # still reported so the answer can carry an explicit "this old guidance
        # no longer applies" warning instead of silently ignoring it.
        superseded = [e for e in scored if e.is_superseded]
        citable = [e for e in scored if e.citable]

        best = citable[0].rerank_score if citable else float("-inf")
        if best < SETTINGS.min_evidence_score:
            # Nothing cleared the bar. Returning [] routes the graph to the safe
            # failure path rather than letting the LM answer from parametric
            # memory (KB-010 "Evidence").
            log.info("no evidence above threshold (best rerank=%.2f)", best)
            return RetrievalResult([], superseded[:2], best)

        return RetrievalResult(citable[:top_n], superseded[:2], best)


def format_evidence(evidence: list[Evidence]) -> str:
    """Render passages for the generator prompt, tagged with the exact id the
    model is required to cite."""
    blocks = []
    for item in evidence:
        blocks.append(f"[{item.source_id}] ({item.passage_id})\n{item.text}")
    return "\n\n---\n\n".join(blocks)
