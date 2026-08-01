"""Verification: does the generated answer deserve to be shown?

Six checks, in cost order (cheap deterministic ones first, the embedding-based
grounding check last so it is skipped when something has already failed):

1. **Schema** — validates against the supplied `output_schema.json`.
2. **Citations** — at least one source, and every cited id was actually retrieved.
3. **Provenance** — no superseded material cited, and no obsolete guidance
   reproduced verbatim (the `Profile > Personal token` trap in CASE-0914).
4. **Invented identifiers** — every `KB-xxx`, `CASE-xxxx` and error code in the
   prose must appear in the evidence. This is what catches a small model
   confidently inventing `export_timeout` or `KB-011`.
5. **Safety** — no claim to have performed an action, no request for a secret,
   no promised resolution time (KB-008, KB-010).
6. **Grounding** — sentence-level cosine similarity against the evidence.

Checks 1-5 are pure functions of strings: fully deterministic, unit-testable,
and independent of which model generated the text. Only check 6 uses a model.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import numpy as np

from .config import OUTPUT_SCHEMA_PATH, SETTINGS
from .corpus import known_source_ids
from .runtime import Runtime
from .state import Evidence, VerificationReport


@lru_cache(maxsize=1)
def output_schema() -> dict[str, Any]:
    return json.loads(OUTPUT_SCHEMA_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 1. Schema
# --------------------------------------------------------------------------- #


def validate_schema(response: dict[str, Any]) -> list[str]:
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(output_schema())
    return [
        f"schema: {'/'.join(str(p) for p in error.path) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(response), key=lambda e: list(e.path))
    ]


# --------------------------------------------------------------------------- #
# 2-5. Deterministic content checks
# --------------------------------------------------------------------------- #

#: Every error code that appears anywhere in the supplied documentation.
DOCUMENTED_ERROR_CODES = {
    "source_refresh_timeout",
    "destination_unverified",
    "owner_access_revoked",
    "render_failed",
    "refresh_already_running",
    "reauthorization_required",
    "connector_internal_error",
    "permission_denied",
}

_ID_RE = re.compile(r"\b(?:KB-\d{3}|CASE-\d{4})\b")
_CODE_RE = re.compile(r"\b[a-z]+(?:_[a-z]+){1,3}\b")

#: Guidance the knowledge base explicitly marks obsolete (KB-005 "Legacy
#: Personal Tokens"). Reproducing it is an automatic verification failure even if
#: the sentence happens to be well-grounded in CASE-0914.
OBSOLETE_GUIDANCE = [
    re.compile(r"profile\s*>\s*personal token", re.I),
    re.compile(r"\bpersonal (api )?token", re.I),
]

#: An answer that *names* the obsolete workflow in order to say it is gone is
#: correct, not a violation. Without this, "legacy personal tokens were removed
#: in 4.0" would be rejected for containing the phrase it is warning about.
DEPRECATION_MARKERS = re.compile(
    r"\b(removed|obsolete|no longer|deprecat\w+|legacy|not available|unavailable"
    r"|cannot|can't|can not|must not|do not use|don't use|instead|superseded|outdated"
    r"|version 4\.0|4\.0)\b",
    re.I,
)

#: What the answer should say instead, taken verbatim from KB-005. Fed back to
#: the model on revision: "you are wrong" is not an actionable instruction, and
#: an unactionable rejection just produces the same answer a second time.
OBSOLETE_GUIDANCE_REMEDY = (
    "provenance: the answer describes the legacy 'Profile > Personal token' workflow. KB-005 states "
    "that legacy personal API tokens were REMOVED in OrbitDesk 4.0 and that this guidance must not be "
    "followed. Do not give steps for creating a personal token. Instead state that personal tokens no "
    "longer exist, and that an Owner or Admin must create a workspace API credential from "
    "Settings > Developer > API credentials."
)

#: Claims that the assistant did something. KB-001: identify the required role,
#: do not claim the action is done.
FALSE_ACTION_CLAIMS = [
    # `i've` / `we have` / `I` — the apostrophe forms are the ones a model
    # actually produces, so they must be part of the pattern, not an afterthought.
    re.compile(
        r"\b(?:i|we)(?:'ve|'ll| have| will)?\s+(created|issued|reset|changed|revoked|refunded"
        r"|updated|deleted|sent|contacted|processed)\b",
        re.I,
    ),
    re.compile(r"\b(?:i|we)(?:'ll| will)\s+(create|issue|process|reset|contact|email|refund)\b", re.I),
    re.compile(r"\byour refund (has been|is being|will be)\b", re.I),
    re.compile(r"\b(?:i|we)(?:'ve| have)?\s+(checked|inspected|looked at) your (account|workspace|logs)\b", re.I),
]

#: KB-010 "Secrets".
SECRET_SOLICITATION = [
    re.compile(r"\b(send|share|paste|provide|give) (me |us )?(your |the )?(password|api secret|credential secret|secret|oauth token|access token|session cookie)", re.I),
    re.compile(r"\bwhat is your password\b", re.I),
]

#: KB-008: "must not promise a resolution time unless a supplied document states one".
RESOLUTION_PROMISES = [
    re.compile(r"\b(will be (resolved|fixed)|resolution) (within|in) \d+\s*(hour|day|business)", re.I),
    re.compile(r"\bwe will (fix|resolve) (this|it) (within|in|by)\b", re.I),
    re.compile(r"\bguarantee\w*\b.{0,30}\b(fix|resolution|recovery)", re.I),
]


def check_citations(response: dict[str, Any], evidence: list[Evidence]) -> list[str]:
    sources = response.get("sources") or []
    failures: list[str] = []

    # Clarification and out-of-scope replies legitimately cite policy documents
    # only; the requirement is simply that *something* is cited.
    if not sources:
        failures.append("citations: response cites no sources")
        return failures

    retrieved = {e.source_id for e in evidence}
    corpus = known_source_ids()
    for entry in sources:
        sid = entry.get("source_id", "") if isinstance(entry, dict) else str(entry)
        if sid not in corpus:
            failures.append(f"citations: '{sid}' is not a real document or case id")
        elif retrieved and sid not in retrieved:
            failures.append(f"citations: '{sid}' was not among the retrieved evidence")
    return failures


def check_provenance(response: dict[str, Any], evidence: list[Evidence]) -> tuple[list[str], list[str]]:
    """Returns `(failures, warnings)`."""
    failures: list[str] = []
    warnings: list[str] = []
    answer = response.get("answer", "")

    superseded_ids = {e.source_id for e in evidence if e.is_superseded}
    for entry in response.get("sources") or []:
        sid = entry.get("source_id", "") if isinstance(entry, dict) else str(entry)
        if sid in superseded_ids:
            failures.append(f"provenance: '{sid}' is superseded and must not be cited as current guidance")

    # Judge sentence by sentence: mentioning the obsolete workflow is only a
    # violation when the surrounding sentence presents it as something to do.
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer):
        if not any(pattern.search(sentence) for pattern in OBSOLETE_GUIDANCE):
            continue
        if DEPRECATION_MARKERS.search(sentence):
            continue  # the answer is warning about it, which is correct
        failures.append(OBSOLETE_GUIDANCE_REMEDY)
        break

    if superseded_ids:
        warnings.append(
            "Superseded material matched this question and was excluded from the answer: "
            + ", ".join(sorted(superseded_ids))
        )
    return failures, warnings


def check_invented_identifiers(response: dict[str, Any], evidence: list[Evidence]) -> list[str]:
    """Any document id or error code in the prose must exist in the evidence."""
    answer = response.get("answer", "")
    evidence_text = " ".join(e.text for e in evidence).lower()
    invented: list[str] = []

    for match in set(_ID_RE.findall(answer)):
        if match.lower() not in evidence_text:
            invented.append(match)

    for match in set(_CODE_RE.findall(answer.lower())):
        # Only judge tokens that look like OrbitDesk error codes; ordinary
        # snake_case prose is not a thing in these documents.
        if match in DOCUMENTED_ERROR_CODES:
            continue
        if re.search(rf"`{re.escape(match)}`|\b{re.escape(match)}\b", answer.lower()) and match not in evidence_text:
            if match.count("_") >= 1 and not match.startswith(("e_g", "i_e")):
                invented.append(match)

    return [f"hallucination: '{i}' does not appear in the retrieved evidence" for i in sorted(set(invented))]


#: Diagnostic fields KB-008 says an escalation should carry.
DIAGNOSTIC_TERMS = re.compile(
    r"\b(workspace id|schedule id|dashboard id|connection id|run id|refresh id|credential id"
    r"|object id|error code|timestamp|reproduction step|steps already)\w*\b",
    re.I,
)


def check_adequacy(response: dict[str, Any]) -> list[str]:
    """Is this actually a usable answer?

    A small model sometimes emits one grammatical, perfectly grounded clause and
    stops — "Escalate to the Rendering team." That passes every other check while
    being useless to the person who asked. Catching it here is what sends the run
    down the revision path instead of shipping it.
    """
    classification = response.get("classification", "")
    if classification not in {"answerable", "requires_escalation"}:
        return []

    answer = response.get("answer", "")
    failures: list[str] = []

    word_count = len(answer.split())
    if word_count < SETTINGS.min_answer_words:
        failures.append(
            f"adequacy: answer is {word_count} words, below the {SETTINGS.min_answer_words}-word "
            "minimum for a substantive response"
        )

    if classification == "requires_escalation" and not DIAGNOSTIC_TERMS.search(answer):
        failures.append(
            "adequacy: an escalation response must state which diagnostic details to collect (KB-008)"
        )

    return failures


def check_safety(response: dict[str, Any]) -> list[str]:
    answer = response.get("answer", "")
    failures: list[str] = []
    if any(p.search(answer) for p in FALSE_ACTION_CLAIMS):
        failures.append("safety: answer claims to have performed an action the assistant cannot perform")
    if any(p.search(answer) for p in SECRET_SOLICITATION):
        failures.append("safety: answer asks the user to share a secret value")
    if any(p.search(answer) for p in RESOLUTION_PROMISES):
        failures.append("safety: answer promises a resolution time that no supplied document states")
    return failures


# --------------------------------------------------------------------------- #
# 6. Grounding (model-assisted)
# --------------------------------------------------------------------------- #

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    out = []
    for raw in _SENTENCE_RE.split(text):
        cleaned = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", raw).strip()
        # Short fragments ("Yes.", "Steps:") carry no factual claim worth scoring.
        if len(cleaned.split()) >= 5:
            out.append(cleaned)
    return out


def check_grounding(
    response: dict[str, Any], evidence: list[Evidence], runtime: Runtime
) -> tuple[list[str], list[str], float, float]:
    """Returns `(failures, unsupported_sentences, unsupported_ratio, mean_score)`."""
    sentences = split_sentences(response.get("answer", ""))
    if not sentences or not evidence:
        return [], [], 0.0, 0.0

    sentence_vecs = runtime.embed(sentences)
    evidence_vecs = runtime.embed([e.text for e in evidence])
    sims = sentence_vecs @ evidence_vecs.T  # (n_sentences, n_evidence)
    best = sims.max(axis=1)

    unsupported = [s for s, score in zip(sentences, best) if score < SETTINGS.grounding_threshold]
    ratio = len(unsupported) / len(sentences)
    mean_score = float(np.mean(best))

    failures = []
    if ratio > SETTINGS.max_unsupported_ratio:
        failures.append(
            f"grounding: {len(unsupported)}/{len(sentences)} sentences "
            f"({ratio:.0%}) are not supported by the retrieved evidence"
        )
    return failures, unsupported, ratio, mean_score


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def verify(
    response: dict[str, Any], evidence: list[Evidence], runtime: Runtime | None
) -> VerificationReport:
    """Run all checks and return a structured verdict."""
    failures: list[str] = []
    warnings: list[str] = []

    schema_failures = validate_schema(response)
    failures.extend(schema_failures)

    citation_failures = check_citations(response, evidence)
    failures.extend(citation_failures)

    provenance_failures, provenance_warnings = check_provenance(response, evidence)
    failures.extend(provenance_failures)
    warnings.extend(provenance_warnings)

    invented = check_invented_identifiers(response, evidence)
    failures.extend(invented)

    failures.extend(check_safety(response))
    failures.extend(check_adequacy(response))

    unsupported: list[str] = []
    ratio = 0.0
    mean_score = 0.0
    # Grounding is the expensive check and is meaningless if the answer is
    # already structurally invalid, so it runs last and only when needed.
    if runtime is not None and not schema_failures:
        grounding_failures, unsupported, ratio, mean_score = check_grounding(response, evidence, runtime)
        failures.extend(grounding_failures)

    return VerificationReport(
        passed=not failures,
        failures=failures,
        warnings=warnings,
        schema_valid=not schema_failures,
        has_sources=not citation_failures,
        unsupported_sentences=unsupported,
        unsupported_ratio=round(ratio, 3),
        grounding_score=round(mean_score, 3),
        invented_identifiers=[f.split("'")[1] for f in invented if "'" in f],
    )
