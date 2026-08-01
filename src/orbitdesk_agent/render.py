"""Human-readable rendering of a run result.

The assignment asks for "both a readable response and structured JSON". The JSON
is the contract; this module is the reading experience.
"""

from __future__ import annotations

from typing import Any

BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
COLORS = {
    "answerable": "\033[32m",
    "requires_clarification": "\033[33m",
    "requires_escalation": "\033[35m",
    "out_of_scope": "\033[31m",
    "safe_failure": "\033[31m",
}


def _c(text: str, code: str, color: bool) -> str:
    return f"{code}{text}{RESET}" if color else text


def render(result: dict[str, Any], *, color: bool = True, show_evidence: bool = True) -> str:
    response = result.get("response", {})
    classification = response.get("classification", "?")
    trace = result.get("trace", {})
    lines: list[str] = []

    lines.append(_c("─" * 78, DIM, color))
    lines.append(_c(f"Q [{result.get('question_id', '?')}] ", BOLD, color) + result.get("question", ""))
    lines.append(_c("─" * 78, DIM, color))
    lines.append("")

    badge = _c(classification.upper(), COLORS.get(classification, ""), color)
    human = "human review required" if response.get("requires_human") else "no human review required"
    lines.append(f"{badge}   confidence {response.get('confidence', 0):.2f}   {_c(human, DIM, color)}")
    lines.append("")
    lines.append(response.get("answer", "").strip())
    lines.append("")

    if response.get("clarification_question"):
        lines.append(_c("Clarification requested:", BOLD, color))
        lines.append(response["clarification_question"])
        lines.append("")

    sources = response.get("sources", [])
    if sources:
        lines.append(_c("Sources", BOLD, color))
        for src in sources:
            passage = src.get("passage", "")
            anchor, _, excerpt = passage.partition(": ")
            lines.append(f"  • {_c(src.get('source_id', '?'), BOLD, color)}  {_c(anchor, DIM, color)}")
            if show_evidence and excerpt:
                lines.append(_c(f"      {excerpt[:150]}…", DIM, color))
        lines.append("")

    for warning in response.get("warnings", []) or []:
        lines.append(_c(f"  ! {warning}", "\033[33m", color))
    if response.get("warnings"):
        lines.append("")

    path = " → ".join(trace.get("path", []))
    lines.append(_c("Graph path", BOLD, color) + f"  {path}")
    verification = result.get("verification")
    if verification:
        verdict = "passed" if verification["passed"] else "FAILED"
        lines.append(
            _c("Verification", BOLD, color)
            + f"  {verdict}  grounding={verification['grounding_score']:.2f}  "
            f"unsupported={verification['unsupported_ratio']:.0%}"
        )
        for failure in verification.get("failures", []):
            lines.append(_c(f"    ✗ {failure}", "\033[31m", color))
    metrics = result.get("metrics", {})
    lines.append(
        _c("Metrics", BOLD, color)
        + f"  latency={metrics.get('latency_ms', 0):.0f} ms  "
        f"steps={trace.get('steps', 0)}  revisions={trace.get('revisions', 0)}  "
        f"device={metrics.get('models', {}).get('device', '?')}"
    )
    lines.append(_c("Reason", BOLD, color) + f"  {response.get('reason', '')}")
    lines.append("")
    return "\n".join(lines)
