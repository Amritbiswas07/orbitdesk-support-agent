"""The typed state shared by every node in the graph.

One `AgentState` instance flows through the whole run. Nodes return *partial*
dicts; LangGraph merges them. `node_trace` uses an additive reducer so each node
appends its own execution record without clobbering earlier ones.
"""

from __future__ import annotations

import operator
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal, TypedDict

Route = Literal[
    "answerable",
    "requires_clarification",
    "requires_escalation",
    "out_of_scope",
]

Classification = Literal[
    "answerable",
    "requires_clarification",
    "requires_escalation",
    "out_of_scope",
    "safe_failure",
]


@dataclass
class Evidence:
    """A retrieved passage plus everything needed to cite and police it."""

    source_id: str  #: e.g. "KB-004" or "CASE-1041"
    passage_id: str  #: stable anchor, e.g. "KB-004#troubleshooting-a-missed-export"
    title: str
    text: str
    kind: Literal["knowledge_base", "resolved_case"]
    status: str = "current"  #: "current" | "resolved" | "escalated" | "superseded"
    dense_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0

    @property
    def is_superseded(self) -> bool:
        return self.status == "superseded"

    @property
    def citable(self) -> bool:
        """Superseded material may inform triage but must never be cited as
        current guidance (README + KB-001 'Source Priority')."""
        return not self.is_superseded

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TriageSignals:
    """Why triage chose the route it chose — deterministic rules first, then the
    zero-shot embedding classifier."""

    matched_rules: list[str] = field(default_factory=list)
    zero_shot_scores: dict[str, float] = field(default_factory=dict)
    decided_by: str = "zero_shot"  #: "rule" | "zero_shot"
    prompt_injection_detected: bool = False
    secret_request_detected: bool = False
    margin: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    """Structured verdict from the verification node."""

    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    schema_valid: bool = True
    has_sources: bool = True
    unsupported_sentences: list[str] = field(default_factory=list)
    unsupported_ratio: float = 0.0
    grounding_score: float = 0.0
    invented_identifiers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NodeEvent:
    """One line of the execution trace."""

    node: str
    detail: str
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentState(TypedDict, total=False):
    # ---- input ---------------------------------------------------------- #
    question: str
    question_id: str

    # ---- triage --------------------------------------------------------- #
    route: Route
    #: What triage decided, preserved when a later node overwrites `route`
    #: (safe_failure) so the trace still shows the real routing decision.
    original_route: Route
    triage_signals: TriageSignals

    # ---- retrieval ------------------------------------------------------ #
    evidence: list[Evidence]
    retrieval_exhausted: bool

    # ---- generation ----------------------------------------------------- #
    draft: dict[str, Any] | None
    raw_generation: str
    generation_feedback: list[str]

    # ---- verification --------------------------------------------------- #
    verification: VerificationReport | None

    # ---- control -------------------------------------------------------- #
    revision_count: int
    step_count: Annotated[int, operator.add]
    node_trace: Annotated[list[NodeEvent], operator.add]
    warnings: Annotated[list[str], operator.add]

    # ---- output --------------------------------------------------------- #
    response: dict[str, Any]
    timings_ms: dict[str, float]


def new_state(question: str, question_id: str = "ad-hoc") -> AgentState:
    """Seed a run. Every accumulator starts empty so reducers behave."""
    return AgentState(
        question=question.strip(),
        question_id=question_id,
        evidence=[],
        draft=None,
        raw_generation="",
        generation_feedback=[],
        verification=None,
        revision_count=0,
        step_count=0,
        node_trace=[],
        warnings=[],
        retrieval_exhausted=False,
        timings_ms={},
    )
