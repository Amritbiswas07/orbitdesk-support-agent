"""Central configuration: model pins, paths and tuned thresholds.

Every model is pinned to an exact Hugging Face repo id *and* commit revision so a
run is reproducible and so `HF_HUB_OFFLINE=1` resolves against the same snapshot
that was downloaded during setup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]

KNOWLEDGE_BASE_DIR = REPO_ROOT / "knowledge_base"
RESOLVED_CASES_PATH = REPO_ROOT / "resolved_cases.json"
SAMPLE_QUESTIONS_PATH = REPO_ROOT / "sample_questions.json"
OUTPUT_SCHEMA_PATH = REPO_ROOT / "output_schema.json"
OUTPUT_DIR = REPO_ROOT / "outputs"
INDEX_CACHE_PATH = REPO_ROOT / ".cache" / "embedding_index.npz"


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelPin:
    """A Hugging Face model pinned to an exact revision."""

    repo_id: str
    revision: str
    note: str = ""

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"{self.repo_id}@{self.revision[:12]}"


# Bi-encoder used for (a) dense retrieval and (b) zero-shot triage scoring.
# 22M params / ~90 MB — negligible load time, runs fine on CPU.
EMBEDDING_MODEL = ModelPin(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    note="bi-encoder, 384-dim, used for retrieval + triage prototypes + grounding",
)

# Cross-encoder reranker. Scores (query, passage) pairs jointly, which fixes the
# classic bi-encoder failure of ranking topically-similar-but-wrong passages high.
RERANKER_MODEL = ModelPin(
    repo_id="cross-encoder/ms-marco-MiniLM-L-6-v2",
    revision="c5ee24cb16019beea0893ab7796b1df96625c6b8",
    note="cross-encoder reranker over the top-k dense candidates",
)

# Generator. Qwen2.5-1.5B-Instruct is the smallest model tested here that
# reliably follows a "answer only from this evidence, emit JSON" instruction.
GENERATOR_MODEL = ModelPin(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    note="instruction-tuned causal LM, fp16 on MPS / bf16 on CUDA / fp32 on CPU",
)

# Lower-latency alternative selected with --fast on constrained hardware.
GENERATOR_MODEL_FAST = ModelPin(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    note="smaller generator for low-RAM machines; weaker instruction following",
)


def all_model_pins() -> list[ModelPin]:
    return [EMBEDDING_MODEL, RERANKER_MODEL, GENERATOR_MODEL, GENERATOR_MODEL_FAST]


# --------------------------------------------------------------------------- #
# Tunable behaviour
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Settings:
    """Thresholds for the deterministic policy layer.

    These live in code (not in prompts) on purpose: routing and verification must
    be reproducible and testable without invoking the language model.
    """

    # -- retrieval ---------------------------------------------------------- #
    dense_top_k: int = 12
    rerank_top_n: int = 5
    #: Below this reranker score nothing retrieved is considered usable evidence
    #: and the graph falls back instead of letting the LM improvise.
    min_evidence_score: float = -6.0
    #: Knowledge-base documents outrank resolved cases (KB-001 "Source Priority").
    kb_precedence_bonus: float = 0.75
    #: Superseded cases stay retrievable (they are useful signal) but can never
    #: outrank current documentation.
    superseded_penalty: float = 4.0

    # -- triage ------------------------------------------------------------- #
    #: Cosine margin the top zero-shot label needs over the runner-up before the
    #: embedding classifier is trusted without a deterministic rule.
    triage_margin: float = 0.08
    #: Absolute similarity the top label must reach before the classifier may
    #: pull a request off the "answerable" default. Measured on this corpus, a
    #: genuine prototype match scores ~0.95 while an unmatched request tops out
    #: near 0.21 — so a low top score means "nothing matched", not "clarify".
    #: Without this floor, MiniLM's noise floor silently becomes the router.
    triage_min_similarity: float = 0.45

    # -- response adequacy --------------------------------------------------- #
    #: Substantive routes need a real answer; a 1.5B model will occasionally emit
    #: a single clause and stop, which is well-formed but useless.
    min_answer_words: int = 25

    # -- verification ------------------------------------------------------- #
    #: A generated sentence is "supported" if its max cosine similarity against
    #: any evidence passage clears this.
    grounding_threshold: float = 0.34
    #: Verification fails when more than this fraction of substantive sentences
    #: are unsupported.
    max_unsupported_ratio: float = 0.34

    # -- generation --------------------------------------------------------- #
    max_new_tokens: int = 420
    #: 0.0 selects greedy decoding for the first attempt. At 0.2 the same
    #: question took different graph paths across runs — the escalation draft was
    #: terse enough to fail the adequacy check on some samples and not others.
    #: For a support agent, reproducibility beats output diversity.
    temperature: float = 0.0
    #: …but a *revision* must not be greedy. Greedy re-decoding of a barely
    #: different prompt reproduced the rejected answer verbatim, wasting the one
    #: retry. The revision deliberately samples so it explores a different
    #: region, and `seed` keeps that reproducible anyway.
    revision_temperature: float = 0.7
    #: Seeded before every generation, so sampled revisions are still repeatable.
    seed: int = 20260801

    # -- loop protection ---------------------------------------------------- #
    #: The graph may revise a failed answer at most this many times.
    max_revisions: int = 1
    #: Hard ceiling on node executions. Any cycle introduced by a future edit
    #: trips this and lands on the safe-failure path instead of hanging.
    max_steps: int = 24

    # -- hardware ----------------------------------------------------------- #
    #: "auto" resolves to mps > cuda > cpu. Override with ORBITDESK_DEVICE.
    device: str = field(default_factory=lambda: os.environ.get("ORBITDESK_DEVICE", "auto"))


SETTINGS = Settings()
