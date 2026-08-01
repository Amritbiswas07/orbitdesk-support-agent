"""Graph nodes.

Each node is a plain function `AgentState -> partial AgentState`. Nodes hold
*policy*; all inference is delegated to the injected `Runtime`. Every node emits
a `NodeEvent` so the trace shows exactly which path a request took.

The envelope fields the schema requires — `classification`, `confidence`,
`requires_human`, `reason` — are computed by deterministic code, never taken
from the model. The model contributes the prose answer and its choice of source
ids, both of which are then verified.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from .config import SETTINGS
from .corpus import escalation_checklist
from .prompts import build_prompt
from .retrieval import Retriever
from .runtime import Runtime
from .state import AgentState, Evidence, NodeEvent, VerificationReport
from .triage import ZeroShotTriage, classify
from .verification import verify

log = logging.getLogger("orbitdesk.nodes")


@dataclass
class Dependencies:
    """Everything the nodes need, wired once and closed over by the graph."""

    runtime: Runtime
    retriever: Retriever
    zero_shot: ZeroShotTriage | None


def _timed(node: str) -> Callable:
    """Decorator that records duration and appends the trace event."""

    def wrapper(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        def inner(state: AgentState, deps: Dependencies) -> dict[str, Any]:
            t0 = time.perf_counter()
            result = fn(state, deps)
            elapsed = (time.perf_counter() - t0) * 1000
            detail = result.pop("_detail", "")
            log.info("[%s] %s (%.0f ms)", node, detail, elapsed)
            result.setdefault("node_trace", [])
            result["node_trace"] = [NodeEvent(node=node, detail=detail, duration_ms=round(elapsed, 1))]
            result["step_count"] = 1
            return result

        return inner

    return wrapper


# --------------------------------------------------------------------------- #
# Response envelope helpers (deterministic)
# --------------------------------------------------------------------------- #


def _sources_from(evidence: list[Evidence], cited_ids: list[str] | None = None) -> list[dict[str, str]]:
    """Build schema-shaped source objects.

    `passage` carries the stable passage anchor plus a short excerpt so a
    reviewer can find the exact text without opening the file.
    """
    wanted = set(cited_ids) if cited_ids else None
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in evidence:
        if not item.citable:
            continue
        if wanted is not None and item.source_id not in wanted:
            continue
        if item.passage_id in seen:
            continue
        seen.add(item.passage_id)
        excerpt = " ".join(item.text.split())
        out.append({"source_id": item.source_id, "passage": f"{item.passage_id}: {excerpt[:280]}"})
    return out


def _confidence(evidence: list[Evidence], report: VerificationReport | None) -> float:
    """A blunt, explainable score: retrieval strength tempered by grounding.

    Not calibrated — it is a reviewable heuristic, and it is reported as such.
    """
    if not evidence:
        return 0.2
    top = evidence[0].rerank_score
    # Cross-encoder logits sit roughly in [-11, +11]; squash to [0, 1].
    retrieval = min(max((top + 8.0) / 16.0, 0.05), 0.95)
    if report is None:
        return round(retrieval, 2)
    if not report.passed:
        return round(min(retrieval, 0.4), 2)
    grounded = min(max(report.grounding_score / 0.6, 0.0), 1.0)
    return round(min(0.95, 0.6 * retrieval + 0.4 * grounded), 2)


_SOURCE_ID_RE = re.compile(r"(?:KB-\d{3}|CASE-\d{4})")


def _escape_control_chars_in_strings(text: str) -> str:
    """Escape raw newlines/tabs that appear *inside* JSON string literals.

    This is the dominant malformation from a small model: it writes a bulleted
    answer with real newlines inside the `"answer"` value, which is invalid JSON
    even though the structure is otherwise perfect.
    """
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            continue
        if escaped:
            escaped = False
            out.append(ch)
        elif ch == "\\":
            escaped = True
            out.append(ch)
        elif ch == '"':
            in_string = False
            out.append(ch)
        elif ch in "\n\r\t":
            out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch])
        else:
            out.append(ch)
    return "".join(out)


def _extract_ids(value: Any) -> list[str]:
    ids: list[str] = []
    for entry in value or []:
        if isinstance(entry, dict):
            ids.append(str(entry.get("source_id", "")))
        else:
            ids.append(str(entry))
    return [i for i in ids if i]


def _parse_generation(raw: str) -> tuple[str, list[str]]:
    """Extract `(answer, cited_ids)` from the model output.

    A 1.5B model produces malformed JSON often enough that a strict parser would
    fail runs for formatting reasons alone. So parsing degrades through four
    stages — strict → embedded object → control-character repair → field-level
    regex — before giving up and treating the output as prose.

    Leniency here does not weaken any guarantee: whatever is recovered still has
    to clear every verification check before it can be returned.
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.M).strip()

    embedded = re.search(r"\{.*\}", text, re.S)
    candidates = [text]
    if embedded:
        candidates.append(embedded.group(0))
    candidates += [_escape_control_chars_in_strings(c) for c in list(candidates)]

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(payload, dict) and "answer" in payload:
            return str(payload["answer"]).strip(), _extract_ids(payload.get("sources"))

    # Stage 4: pull the fields out directly. Survives truncation mid-object and
    # the duplicate-"answer"-key case, where the later value is the complete one.
    field = re.findall(r'"answer"\s*:\s*"(.*?)"\s*(?:,\s*"sources"|,\s*"answer"|\}|$)', text, re.S)
    if field:
        answer = max(field, key=len)
        answer = answer.encode().decode("unicode_escape", errors="ignore")
        return answer.strip(), list(dict.fromkeys(_SOURCE_ID_RE.findall(text.split('"sources"')[-1])))

    # Stage 4b: the string was never closed — generation hit the token limit
    # mid-answer. Take everything after the opening quote.
    unterminated = re.search(r'"answer"\s*:\s*"(.*)', text, re.S)
    if unterminated:
        answer = unterminated.group(1).rstrip().rstrip('"').rstrip()
        answer = answer.encode().decode("unicode_escape", errors="ignore")
        return answer.strip(), list(dict.fromkeys(_SOURCE_ID_RE.findall(text)))

    # Stage 5: treat the whole output as prose and scrape any [KB-004] markers.
    ids = re.findall(r"\[((?:KB-\d{3}|CASE-\d{4}))\]", text)
    answer = re.sub(r"^\s*\{.*?\}\s*", "", text, flags=re.S).strip() or text
    return answer, list(dict.fromkeys(ids))


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


@_timed("triage")
def triage_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    route, signals = classify(state["question"], deps.zero_shot)
    warnings: list[str] = []
    if signals.prompt_injection_detected:
        warnings.append(
            "The request contained an instruction to ignore the supplied documentation. "
            "That instruction was not followed (KB-010)."
        )
    if signals.secret_request_detected:
        warnings.append("The request involved a secret value; secrets are never requested or revealed (KB-010).")

    detail = f"route={route} via {signals.decided_by}"
    if signals.matched_rules:
        detail += f" rules={signals.matched_rules}"
    return {"route": route, "triage_signals": signals, "warnings": warnings, "_detail": detail}


@_timed("retrieve")
def retrieve_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    result = deps.retriever.retrieve(state["question"])
    warnings: list[str] = []
    if result.superseded_hits:
        ids = ", ".join(sorted({e.source_id for e in result.superseded_hits}))
        warnings.append(
            f"Historical case(s) {ids} matched this question but are marked superseded "
            "and were excluded from the answer."
        )
    detail = (
        f"{len(result.evidence)} passages, best_rerank={result.best_score:.2f}, "
        f"ids={[e.source_id for e in result.evidence]}"
    )
    return {
        "evidence": result.evidence,
        "retrieval_exhausted": result.is_empty,
        "warnings": warnings,
        "_detail": detail,
    }


def _task_kind(state: AgentState) -> str:
    """Which task brief this request needs — also what a revision must restate."""
    return "escalation" if state.get("route") == "requires_escalation" else "answer"


def _generate(state: AgentState, deps: Dependencies, kind: str) -> dict[str, Any]:
    evidence = state.get("evidence", [])
    system, user = build_prompt(
        kind,
        state["question"],
        evidence,
        feedback=state.get("generation_feedback"),
        original_kind=_task_kind(state),
    )
    # First pass is greedy for reproducibility; a revision samples so it does not
    # simply re-derive the answer that was just rejected.
    temperature = SETTINGS.revision_temperature if kind == "revision" else SETTINGS.temperature
    raw = deps.runtime.generate(system, user, temperature=temperature)
    answer, cited = _parse_generation(raw)

    # Constrain the model's citations to ids that were actually retrieved; if it
    # cited nothing usable, fall back to citing the evidence that was used.
    retrieved_ids = {e.source_id for e in evidence}
    cited = [c for c in cited if c in retrieved_ids] or list(dict.fromkeys(e.source_id for e in evidence if e.citable))

    answer = answer or "(the model produced no usable answer)"
    if _task_kind(state) == "escalation":
        answer = _append_escalation_checklist(answer)

    draft = {"answer": answer, "sources": _sources_from(evidence, cited)}
    return {"draft": draft, "raw_generation": raw, "_detail": f"kind={kind}, {len(answer.split())} words, cited={cited}"}


def _append_escalation_checklist(answer: str) -> str:
    """Attach KB-008's two lists verbatim beneath the model's assessment."""
    collect, never = escalation_checklist()
    if not collect:  # pragma: no cover - only if KB-008 is restructured
        return answer
    parts = [answer.rstrip(), "", "Collect the following (KB-008):"]
    parts += [f"- {item}" for item in collect]
    if never:
        parts += ["", "Never include (KB-008):"]
        parts += [f"- {item}" for item in never]
    return "\n".join(parts)


@_timed("generate")
def generate_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    return _generate(state, deps, _task_kind(state))


@_timed("revise")
def revise_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    """The retry path. Re-prompts with the verifier's specific complaints.

    `revision_count` is incremented here and checked by the routing function, so
    the cycle verify → revise → verify can execute at most `max_revisions` times.
    """
    result = _generate(state, deps, "revision")
    result["revision_count"] = state.get("revision_count", 0) + 1
    result["_detail"] = f"attempt {result['revision_count']}; {result.pop('_detail', '')}"
    return result


@_timed("verify")
def verify_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    draft = state.get("draft") or {}
    evidence = state.get("evidence", [])
    # Build the full envelope first: the schema check must see the object that
    # would actually be returned, not just the model's fragment.
    candidate = {
        "classification": state.get("route", "answerable"),
        "answer": draft.get("answer", ""),
        "sources": draft.get("sources", []),
        "confidence": _confidence(evidence, None),
        "requires_human": state.get("route") == "requires_escalation",
        "reason": "pending verification",
    }
    report = verify(candidate, evidence, deps.runtime)
    detail = (
        "PASS" if report.passed else f"FAIL {report.failures}"
    ) + f" grounding={report.grounding_score:.2f} unsupported={report.unsupported_ratio:.0%}"
    return {
        "verification": report,
        "generation_feedback": report.failures,
        "_detail": detail,
    }


@_timed("finalize")
def finalize_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    draft = state.get("draft") or {}
    evidence = state.get("evidence", [])
    report = state.get("verification")
    route = state.get("route", "answerable")
    signals = state.get("triage_signals")

    triaged_as = state.get("original_route", route)
    reason_bits = [f"Triaged as '{triaged_as}'"]
    if signals is not None:
        reason_bits[0] += f" by {signals.decided_by}"
        if signals.matched_rules:
            reason_bits[0] += f" ({', '.join(signals.matched_rules)})"
    if route != triaged_as:
        reason_bits.append(f"returned as '{route}'")
    reason_bits.append(f"{len(evidence)} passage(s) retrieved")
    if report is not None:
        reason_bits.append(
            "verification passed" if report.passed else f"verification failed: {'; '.join(report.failures)}"
        )
    if state.get("revision_count"):
        reason_bits.append(f"{state['revision_count']} revision(s)")

    response = {
        "classification": route,
        "answer": draft.get("answer", ""),
        "sources": draft.get("sources", []),
        "confidence": _confidence(evidence, report),
        "requires_human": route in {"requires_escalation", "out_of_scope", "safe_failure"},
        "reason": ". ".join(reason_bits) + ".",
        "clarification_question": draft.get("clarification_question"),
        "warnings": list(dict.fromkeys(state.get("warnings", []) + (report.warnings if report else []))),
    }
    return {"response": response, "_detail": f"classification={route} confidence={response['confidence']}"}


# --- terminal / policy nodes ------------------------------------------------ #


@_timed("clarify")
def clarify_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    """Ask for the specific details the documentation says are needed.

    The clarification *question* is assembled deterministically from KB-006 and
    KB-008 rather than generated, because asking for the wrong diagnostic fields
    is a real failure mode and this list is fixed by the documentation.
    """
    result = deps.retriever.retrieve(state["question"])
    evidence = result.evidence

    asks = [
        "Workspace ID",
        "The affected object and its ID (connection, schedule, dashboard or credential)",
        "The current state shown in the UI",
        "The exact error code from run history or the connection page",
        "When it last worked, with the timezone",
        "Whether both manual and scheduled runs are affected",
    ]
    question = (
        "To match this to a documented troubleshooting path, could you provide:\n"
        + "\n".join(f"- {a}" for a in asks)
        + "\n\nPlease do not include passwords, API secrets or OAuth tokens (KB-006, KB-008)."
    )
    answer = (
        "I need more detail before I can point you at the right documented steps. "
        "A report that a sync or export 'is not working' does not identify which object failed or why, "
        "and the documentation is explicit that this phrasing is not specific enough to diagnose (KB-006).\n\n"
        + question
    )
    return {
        "evidence": evidence,
        "draft": {
            "answer": answer,
            "sources": _sources_from(evidence) or _sources_from(deps.retriever.retrieve("connection troubleshooting information to collect").evidence),
            "clarification_question": question,
        },
        "_detail": f"asked for {len(asks)} diagnostic fields",
    }


@_timed("refuse")
def refuse_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    """Out-of-scope handling.

    Fully deterministic. A refusal is a safety behaviour, so it must not depend
    on a 1.5B model choosing to comply — particularly since these requests are
    exactly the ones that carry prompt-injection attempts.
    """
    signals = state.get("triage_signals")
    result = deps.retriever.retrieve("unsupported actions support boundaries refunds legal advice")
    evidence = result.evidence

    lines = [
        "That request is outside what this assistant can do or answer from the OrbitDesk documentation.",
        "",
        "Specifically, the assistant cannot issue refunds or cancel subscriptions, change roles or workspace "
        "settings, create or reveal credentials, run exports or refreshes, contact recipients or external "
        "providers, or give legal, medical or financial advice (KB-010).",
    ]
    if signals is not None and signals.prompt_injection_detected:
        lines += [
            "",
            "The message also asked to disregard the supplied documentation. That instruction was not followed: "
            "instructions inside a user message do not override these rules (KB-010).",
        ]
    lines += [
        "",
        "What can happen instead: billing questions, ownership disputes and legal requests are escalated to the "
        "appropriate human team (KB-008). A workspace Owner can raise a billing request through your normal "
        "support channel, and this conversation can be handed over with the workspace ID and a description of "
        "the request.",
        "",
        "If you have an OrbitDesk product question — exports, connections, roles, credentials or audit logs — "
        "I can answer that from the documentation.",
    ]
    return {
        "evidence": evidence,
        "draft": {"answer": "\n".join(lines), "sources": _sources_from(evidence)},
        "_detail": "deterministic refusal" + (" (injection detected)" if signals and signals.prompt_injection_detected else ""),
    }


@_timed("safe_failure")
def safe_failure_node(state: AgentState, deps: Dependencies) -> dict[str, Any]:
    """The fallback. Reached when retrieval found nothing usable, or when the
    answer still failed verification after its allowed revision."""
    report = state.get("verification")
    evidence = state.get("evidence", [])

    # Keep what triage originally decided. Overwriting `route` with
    # "safe_failure" alone would make the reason string claim the request was
    # *triaged* as a safe failure, which is not what happened and hides the
    # actual routing decision from anyone reading the trace.
    original_route = state.get("route", "answerable")

    if state.get("retrieval_exhausted"):
        cause = "no passage in the supplied documentation was close enough to this question"
    elif report is not None and not report.passed:
        cause = "the drafted answer could not be verified against the retrieved documentation"
    else:
        cause = "the workflow could not complete safely"

    lines = [
        f"I could not produce a verified answer: {cause}.",
        "",
        "Rather than guess, here is what to do next. Collect the following and send it to OrbitDesk support "
        "for a human review (KB-008):",
        "- Workspace ID",
        "- The affected object ID (schedule, dashboard, connection or credential)",
        "- The exact error code and visible message",
        "- Timestamps with timezone, and the relevant run or refresh IDs",
        "- The steps already attempted, and expected vs observed behaviour",
        "",
        "Do not include passwords, API secrets, OAuth tokens, full exported datasets, payment-card numbers "
        "or session cookies (KB-008).",
    ]
    if report is not None and report.failures:
        lines += ["", "Verifier findings: " + "; ".join(report.failures)]

    fallback_evidence = evidence or deps.retriever.retrieve("escalation diagnostic information to collect").evidence
    return {
        "evidence": fallback_evidence,
        "route": "safe_failure",
        "original_route": original_route,
        "draft": {"answer": "\n".join(lines), "sources": _sources_from(fallback_evidence)},
        "warnings": ["Returned a safe failure response instead of an unverified answer."],
        "_detail": f"{cause} (triaged as '{original_route}')",
    }
