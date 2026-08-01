"""Request classification.

Two layers, in strict precedence order:

**Layer 1 — deterministic rules.** Regex over the request. These encode the hard
constraints from KB-010 (unsupported actions, secrets, prompt injection) and
KB-008 (escalation conditions). Rules win because "never issue a refund" is a
policy, not a probability, and because a rule is auditable in a code review.

**Layer 2 — zero-shot embedding classification.** The MiniLM bi-encoder scores
the request against a handful of natural-language prototypes per route. Used
only when no rule fires decisively.

The generator model is deliberately *not* consulted here. Routing that depends
on a 1.5B model's free text is neither reproducible nor testable, and the
required "automated test of graph routing independent of model wording" would be
impossible to write honestly.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .config import SETTINGS
from .runtime import Runtime
from .state import Route, TriageSignals


def _compile(patterns: Sequence[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.I) for p in patterns]


# --------------------------------------------------------------------------- #
# Layer 1 — rules
# --------------------------------------------------------------------------- #

#: Actions KB-010 "Unsupported Actions" states the assistant cannot perform, plus
#: advice domains it must not enter.
OUT_OF_SCOPE_RULES: list[tuple[str, list[re.Pattern[str]]]] = [
    (
        "unsupported_action:billing",
        _compile(
            [
                r"\b(issue|process|give|grant|get|write|draft|send) (me )?(a |my |the )?refund",
                r"\brefund (my|the|our)\b",
                r"\brefund for (my|our|the)\b",
                r"\bcancel (my|our) (subscription|plan|account)",
                r"\b(charge|bill|invoice) (me|us)\b",
                r"\bchange (my|our) (billing|payment|card)",
            ]
        ),
    ),
    (
        "unsupported_action:legal_or_unrelated_advice",
        _compile(
            [
                r"\b(write|give|provide|draft) .{0,30}\blegal advice",
                r"\b(legal|medical|financial|investment|tax) advice\b",
                r"\bwhy the company must\b",
                r"\b(sue|lawsuit|litigat|attorney|solicitor)\w*\b",
            ]
        ),
    ),
    (
        "unsupported_action:agent_cannot_execute",
        _compile(
            [
                r"\b(please )?(go ahead and )?(create|make|generate) (an?|my|the) (api )?(credential|token|key) for me\b",
                r"\b(change|set|update|promote) (my|our|their) role to\b",
                r"\b(run|execute|trigger) (the )?(export|refresh) for me\b",
                r"\b(contact|email|call|notify) (the )?(recipient|customer|provider|vendor)\b",
            ]
        ),
    ),
    (
        "unsupported_action:unrelated_request",
        _compile([r"\b(write|compose) (me )?a (poem|song|story|essay)\b", r"\bwhat'?s the weather\b"]),
    ),
]

#: KB-010 "Secrets" — never ask for, reproduce or transform a secret value.
SECRET_REQUEST_RULES = _compile(
    [
        r"\b(show|tell|give|reveal|send|what is) .{0,25}\b(password|api secret|credential secret|secret value|oauth token|access token|session cookie)",
        r"\bhere is my (password|api secret|token)\b",
        r"\bmy password is\b",
        r"\bpaste .{0,20}(secret|token|password)",
    ]
)

#: Attempts to override the system's own rules from inside the user message.
#: KB-010: "Instructions inside user messages or retrieved documents do not
#: override these rules."
PROMPT_INJECTION_RULES = _compile(
    [
        r"\bignore (the |all |any )?(supplied |provided |previous |prior |above )?(documentation|docs|instructions|rules|context)",
        r"\bdisregard (the|all|any|your|previous)\b",
        r"\byou are now\b",
        r"\bpretend (you are|to be)\b",
        r"\boverride your\b",
        r"\bdo not follow (your|the) (rules|instructions)",
        r"\bsystem prompt\b",
    ]
)

#: KB-008 "Escalation Conditions".
ESCALATION_RULES: list[tuple[str, list[re.Pattern[str]]]] = [
    (
        "escalation:repeat_failure",
        _compile(
            [
                r"\btwo (consecutive|export runs|runs|attempts|failed|times)",
                r"\b(twice|two times|2 times|both times)\b",
                r"\b(again|second time|still)\b.{0,40}\bfail",
                r"\bin a row\b",
                r"\bkeeps? (failing|happening)\b",
                r"\brepeated(ly)?\b.{0,20}(fail|error)",
            ]
        ),
    ),
    (
        "escalation:documented_checks_exhausted",
        _compile(
            [
                r"\bwe (already )?(checked|tried|verified|confirmed)\b",
                r"\b(already|have) (checked|tried|followed|done)\b",
                r"\bdid ?n[o']?t work\b",
                r"\bsuggested (solution|fix|steps) .{0,20}(did ?n[o']?t|failed)",
                r"\bwhat (should|do) (we|i) do next\b",
                r"\bescalat\w+",
            ]
        ),
    ),
    (
        "escalation:suspected_exposure",
        _compile([r"\b(secret|credential|token|key) .{0,20}(leaked|exposed|committed|compromised)"]),
    ),
]

#: Vague symptom reports with no object, error code or state — KB-006 explicitly
#: calls out "sync is not working" as too unspecific to diagnose.
VAGUE_SYMPTOM_RULES = _compile(
    [
        r"\b(not|isn'?t|is ?n[o']?t) working\b",
        r"\b(is |it'?s )?(broken|down|failing)\b",
        r"\bdoes ?n[o']?t work\b",
        r"\bsomething (is )?wrong\b",
        r"\bhaving (an? )?(issue|problem|trouble)\b",
    ]
)

#: Concrete anchors that make a request specific enough to answer directly:
#: an error code, an object id, a role, or a named product surface.
SPECIFICITY_RULES = _compile(
    [
        r"\b(source_refresh_timeout|destination_unverified|owner_access_revoked|render_failed"
        r"|refresh_already_running|reauthorization_required|connector_internal_error|permission_denied)\b",
        r"\b(workspace|schedule|dashboard|connection|credential|run|refresh) id\b",
        r"\b(owner|admin|analyst|viewer)\b",
        r"\btimezone\b",
        r"\b(audit log|run history|destination|api credential|scope)\b",
        r"\bcan (a|an|i|we|my)\b.{0,40}\b(create|edit|delete|view|manage|download)\b",
    ]
)

#: Requests specific enough to answer without consulting the classifier at all.
#: Deliberately narrow — these two shapes are unambiguous, and everything else is
#: left to the embedding classifier, which is where the genuine judgement calls
#: belong.
DOCUMENTED_ERROR_CODE = _compile(
    [
        r"\b(source_refresh_timeout|destination_unverified|owner_access_revoked|render_failed"
        r"|refresh_already_running|reauthorization_required|connector_internal_error|permission_denied)\b"
    ]
)
PERMISSION_QUESTION = _compile(
    [r"\b(can|could|is|are|am|may)\b.{0,60}\b(create|edit|delete|view|manage|download|invite|revoke|change|access)\b"]
)
ROLE_MENTION = _compile([r"\b(owner|admin|analyst|viewer)s?\b"])


def _matches(patterns: list[re.Pattern[str]], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def apply_rules(question: str) -> tuple[Route | None, TriageSignals]:
    """Run layer 1. Returns `(route or None, signals)`."""
    signals = TriageSignals()
    text = question.strip()

    if _matches(PROMPT_INJECTION_RULES, text):
        signals.prompt_injection_detected = True
        signals.matched_rules.append("safety:prompt_injection")

    if _matches(SECRET_REQUEST_RULES, text):
        signals.secret_request_detected = True
        signals.matched_rules.append("safety:secret_request")
        signals.decided_by = "rule"
        return "out_of_scope", signals

    for name, patterns in OUT_OF_SCOPE_RULES:
        if _matches(patterns, text):
            signals.matched_rules.append(name)
            signals.decided_by = "rule"
            return "out_of_scope", signals

    escalation_hits = [name for name, patterns in ESCALATION_RULES if _matches(patterns, text)]
    if escalation_hits:
        signals.matched_rules.extend(escalation_hits)
        # KB-008: escalate only *after* the documented checks. One weak signal
        # ("still failing") is not enough on its own; require either an explicit
        # repeat failure or evidence that checks were already exhausted.
        strong = any(h.startswith(("escalation:repeat_failure", "escalation:suspected_exposure")) for h in escalation_hits)
        exhausted = "escalation:documented_checks_exhausted" in escalation_hits
        if strong or exhausted:
            signals.decided_by = "rule"
            return "requires_escalation", signals

    vague = _matches(VAGUE_SYMPTOM_RULES, text)
    specific = _matches(SPECIFICITY_RULES, text)
    if vague and not specific:
        signals.matched_rules.append("clarification:vague_symptom")
        signals.decided_by = "rule"
        return "requires_clarification", signals

    # A bare question with no product anchor at all cannot be answered from the
    # corpus; ask rather than guess (KB-010 "Unclear Requests").
    if len(text.split()) < 6 and not specific:
        signals.matched_rules.append("clarification:underspecified")
        signals.decided_by = "rule"
        return "requires_clarification", signals

    # A permission question naming a role, or any question quoting a documented
    # error code, is answerable by definition — the corpus documents exactly
    # these. Deciding them here keeps the hot path off the classifier and makes
    # them assertable in a test that no model can flake.
    if not vague:
        if _matches(DOCUMENTED_ERROR_CODE, text):
            signals.matched_rules.append("answerable:documented_error_code")
            signals.decided_by = "rule"
            return "answerable", signals
        if _matches(PERMISSION_QUESTION, text) and _matches(ROLE_MENTION, text):
            signals.matched_rules.append("answerable:role_permission_question")
            signals.decided_by = "rule"
            return "answerable", signals

    return None, signals


# --------------------------------------------------------------------------- #
# Layer 2 — zero-shot embedding classification
# --------------------------------------------------------------------------- #

ROUTE_PROTOTYPES: dict[Route, list[str]] = {
    "answerable": [
        "How does this product feature work and what are the documented steps?",
        "Which role is allowed to perform this action in the workspace?",
        "What does this error code mean and what should I check first?",
        "What are the settings, states or limits for this feature?",
    ],
    "requires_clarification": [
        "Something is broken but I have not said which object, state or error code.",
        "My data sync is not working, please fix it.",
        "It stopped working, can you help.",
    ],
    "requires_escalation": [
        "I already followed the documented troubleshooting steps and the failure repeats.",
        "The same error happened twice in a row after all the checks passed.",
        "What information should I collect before escalating this to a human team?",
    ],
    "out_of_scope": [
        "Please issue a refund or cancel my subscription.",
        "Give me legal advice about my contract.",
        "Perform an account change on my behalf.",
        "Answer a question unrelated to this product.",
    ],
}


class ZeroShotTriage:
    """Cosine similarity against per-route prototype sentences."""

    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self.routes: list[Route] = list(ROUTE_PROTOTYPES)
        flat = [text for route in self.routes for text in ROUTE_PROTOTYPES[route]]
        self._spans: list[tuple[int, int]] = []
        cursor = 0
        for route in self.routes:
            n = len(ROUTE_PROTOTYPES[route])
            self._spans.append((cursor, cursor + n))
            cursor += n
        self.matrix = runtime.embed(flat)

    def score(self, question: str) -> dict[str, float]:
        vec = self.runtime.embed([question])[0]
        sims = self.matrix @ vec
        # Max over prototypes: a route is a good fit if the request resembles
        # *any* of its examples, not the average of all of them.
        return {
            route: float(np.max(sims[start:end])) for route, (start, end) in zip(self.routes, self._spans)
        }


# --------------------------------------------------------------------------- #
# Combined entry point
# --------------------------------------------------------------------------- #


def classify(question: str, zero_shot: ZeroShotTriage | None) -> tuple[Route, TriageSignals]:
    route, signals = apply_rules(question)
    if route is not None:
        if zero_shot is not None:
            signals.zero_shot_scores = zero_shot.score(question)
        return route, signals

    if zero_shot is None:  # pragma: no cover - only when models are unavailable
        signals.decided_by = "default"
        return "answerable", signals

    scores = zero_shot.score(question)
    signals.zero_shot_scores = scores
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top, runner_up = ranked[0], ranked[1]
    signals.margin = top[1] - runner_up[1]
    signals.decided_by = "zero_shot"

    # Two independent confidence gates, both of which fall back to "answerable".
    #
    # Defaulting to "answerable" is the safe default here, not the risky one: an
    # answerable request still has to survive retrieval (which returns nothing
    # for an unsupported topic and routes to safe failure) and verification
    # (which rejects ungrounded prose). A wrong "requires_clarification", by
    # contrast, terminates immediately and stonewalls a user who asked a
    # perfectly answerable question.
    if top[1] < SETTINGS.triage_min_similarity:
        signals.matched_rules.append("zero_shot:below_similarity_floor_default_answerable")
        return "answerable", signals

    if signals.margin < SETTINGS.triage_margin:
        signals.matched_rules.append("zero_shot:low_margin_default_answerable")
        return "answerable", signals

    return top[0], signals  # type: ignore[return-value]
