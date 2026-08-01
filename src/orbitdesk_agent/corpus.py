"""Deterministic corpus construction.

No model is involved here. Markdown documents are split on `##` headings so every
chunk is a self-contained, human-checkable passage with a stable id
(`KB-004#run-sequence`). Resolved cases become one chunk each, keeping their
`status` so the policy layer can demote superseded guidance.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import KNOWLEDGE_BASE_DIR, RESOLVED_CASES_PATH
from .state import Evidence

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


@dataclass(frozen=True)
class Chunk:
    """An indexable unit of the corpus."""

    source_id: str
    passage_id: str
    title: str
    text: str
    kind: str
    status: str
    filename: str

    def to_evidence(self, **scores: float) -> Evidence:
        return Evidence(
            source_id=self.source_id,
            passage_id=self.passage_id,
            title=self.title,
            text=self.text,
            kind=self.kind,  # type: ignore[arg-type]
            status=self.status,
            **scores,
        )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Minimal YAML-ish frontmatter reader.

    The supplied files use flat `key: value` pairs only, so a dependency-free
    parser keeps the corpus loader importable without PyYAML.
    """
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, raw[match.end() :]


def load_knowledge_base(directory: Path = KNOWLEDGE_BASE_DIR) -> list[Chunk]:
    """Split every KB document into one chunk per `##` section.

    The document preamble (text between the H1 and the first H2) becomes its own
    `#overview` chunk so short documents are never lost.
    """
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        meta, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
        doc_id = meta.get("document_id") or path.stem.upper()
        doc_title = meta.get("title", path.stem)
        status = meta.get("status", "current")

        # Drop the H1; sections are keyed off H2.
        body = re.sub(r"^\s*#\s+.*\n", "", body, count=1)
        parts = re.split(r"^##\s+(.+)$", body, flags=re.M)

        preamble = parts[0].strip()
        if preamble:
            chunks.append(
                Chunk(
                    source_id=doc_id,
                    passage_id=f"{doc_id}#overview",
                    title=doc_title,
                    text=f"{doc_title}\n\n{preamble}",
                    kind="knowledge_base",
                    status=status,
                    filename=path.name,
                )
            )

        for heading, section in zip(parts[1::2], parts[2::2]):
            section = section.strip()
            if not section:
                continue
            chunks.append(
                Chunk(
                    source_id=doc_id,
                    passage_id=f"{doc_id}#{_slug(heading)}",
                    title=f"{doc_title} — {heading.strip()}",
                    # Prefixing the titles gives the bi-encoder lexical anchors
                    # that a bare bullet list ("Active: Eligible to run…") lacks.
                    text=f"{doc_title} — {heading.strip()}\n\n{section}",
                    kind="knowledge_base",
                    status=status,
                    filename=path.name,
                )
            )
    return chunks


def _case_to_text(case: dict[str, Any]) -> str:
    lines = [f"Resolved case {case['case_id']}: {case['title']}"]
    lines.append(f"Status: {case.get('status', 'resolved')} (product version {case.get('product_version', '?')})")
    if case.get("symptoms"):
        lines.append("Symptoms: " + "; ".join(case["symptoms"]))
    if case.get("resolution"):
        lines.append("Resolution: " + "; ".join(case["resolution"]))
    if case.get("important_limit"):
        lines.append(f"Important limit: {case['important_limit']}")
    if case.get("superseded_reason"):
        lines.append(f"SUPERSEDED — {case['superseded_reason']}")
    if case.get("source_documents"):
        lines.append("Related documents: " + ", ".join(case["source_documents"]))
    return "\n".join(lines)


def load_resolved_cases(path: Path = RESOLVED_CASES_PATH) -> list[Chunk]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for case in payload.get("cases", []):
        chunks.append(
            Chunk(
                source_id=case["case_id"],
                passage_id=case["case_id"],
                title=case["title"],
                text=_case_to_text(case),
                kind="resolved_case",
                status=case.get("status", "resolved"),
                filename=path.name,
            )
        )
    return chunks


def load_corpus() -> list[Chunk]:
    """Full corpus: knowledge base first, then resolved cases."""
    return load_knowledge_base() + load_resolved_cases()


def _bullets(text: str) -> list[str]:
    return [line.lstrip("-* ").strip() for line in text.splitlines() if line.lstrip().startswith(("-", "*"))]


def escalation_checklist() -> tuple[list[str], list[str]]:
    """The two lists from KB-008, read out of the document itself.

    Returns `(collect, never_collect)`.

    Why this is code and not a prompt: the generator is a 1.5B model, and asked
    to produce an assessment *and* two exact enumerations it reliably emits the
    assessment and then either stops or recites the instructions back. The
    contents of these lists are fixed by KB-008 and are the safety-critical part
    of an escalation — getting "do not send API secrets" wrong is the one failure
    that actually matters. So the model writes the judgement, and the enumeration
    is lifted verbatim from the document. Parsing the file rather than hardcoding
    the items means editing KB-008 changes the output.
    """
    chunks = {c.passage_id: c.text for c in load_knowledge_base()}
    collect = _bullets(chunks.get("KB-008#information-to-collect", ""))
    never = _bullets(chunks.get("KB-008#information-never-to-collect", ""))
    return collect, never


def known_source_ids() -> set[str]:
    """Every id a response is allowed to cite. Used by verification to catch
    invented references such as `KB-042`."""
    return {chunk.source_id for chunk in load_corpus()}
