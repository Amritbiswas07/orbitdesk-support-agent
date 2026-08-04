"""LangGraph wiring.

                              ┌──────────┐
                    START ───►│  triage  │
                              └────┬─────┘
                     route_after_triage (conditional)
              ┌────────────────┬───┴────────┬─────────────────┐
              ▼                ▼            ▼                 ▼
        ┌──────────┐    ┌──────────┐  ┌──────────┐      (escalation
        │ retrieve │    │ retrieve │  │ clarify  │       shares the
        └────┬─────┘    └──────────┘  └────┬─────┘       retrieve path)
             │  route_after_retrieval       │
        ┌────┴──────┐                       │
        ▼           ▼                       │
   ┌──────────┐  ┌──────────────┐           │
   │ generate │  │ safe_failure │◄──┐       │
   └────┬─────┘  └──────┬───────┘   │       │
        ▼               │           │       │
   ┌──────────┐         │           │       │       ┌────────┐
   │  verify  │─────────┼───────────┘       │  ┌───►│ refuse │
   └────┬─────┘  route_after_verification   │  │    └───┬────┘
        │                                   │  │        │
        │ (fail & budget left)               │  │        │
        ▼                                    ▼  │        ▼
   ┌──────────┐                          ┌──────────────┐
   │  revise  │─────────────────────────►│   finalize   │───► END
   └──────────┘   (back to verify)       └──────────────┘

Three conditional edges, one cycle (verify ⇄ revise) bounded by two independent
counters, and a fallback node reachable from two different failure modes.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, Callable, Iterator

from langgraph.graph import END, START, StateGraph

from .config import SETTINGS
from .nodes import (
    Dependencies,
    clarify_node,
    finalize_node,
    generate_node,
    refuse_node,
    retrieve_node,
    revise_node,
    safe_failure_node,
    triage_node,
    verify_node,
)
from .retrieval import Retriever
from .runtime import Runtime, build_local_runtime
from .state import AgentState, new_state
from .triage import ZeroShotTriage

log = logging.getLogger("orbitdesk.graph")


# --------------------------------------------------------------------------- #
# Conditional routing functions (pure, deterministic, individually testable)
# --------------------------------------------------------------------------- #


def route_after_triage(state: AgentState) -> str:
    """Answerable and escalation requests both need evidence, so both go through
    retrieval; they diverge later in the prompt used by `generate`."""
    route = state.get("route", "answerable")
    if route == "out_of_scope":
        return "refuse"
    if route == "requires_clarification":
        return "clarify"
    return "retrieve"


def route_after_retrieval(state: AgentState) -> str:
    """No usable evidence means the fallback, not an improvised answer."""
    if state.get("retrieval_exhausted") or not state.get("evidence"):
        return "safe_failure"
    return "generate"


def route_after_verification(state: AgentState) -> str:
    """The retry decision, and the loop guard.

    Two independent bounds:
      * `revision_count` caps purposeful retries at `max_revisions`.
      * `step_count` caps total node executions, so any future edge that
        accidentally creates a cycle degrades to a safe failure rather than
        spinning forever.
    """
    if state.get("step_count", 0) >= SETTINGS.max_steps:
        log.warning("step budget exhausted (%d) — forcing safe failure", state.get("step_count"))
        return "safe_failure"

    report = state.get("verification")
    if report is not None and report.passed:
        return "finalize"

    if state.get("revision_count", 0) < SETTINGS.max_revisions:
        return "revise"

    return "safe_failure"


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


def _bind(fn: Callable, deps: Dependencies) -> Callable[[AgentState], dict[str, Any]]:
    """Close each node over its dependencies so LangGraph sees `state -> dict`."""

    @functools.wraps(fn)
    def bound(state: AgentState) -> dict[str, Any]:
        return fn(state, deps)

    return bound


def build_graph(deps: Dependencies):
    builder = StateGraph(AgentState)

    for name, fn in [
        ("triage", triage_node),
        ("retrieve", retrieve_node),
        ("generate", generate_node),
        ("verify", verify_node),
        ("revise", revise_node),
        ("clarify", clarify_node),
        ("refuse", refuse_node),
        ("safe_failure", safe_failure_node),
        ("finalize", finalize_node),
    ]:
        builder.add_node(name, _bind(fn, deps))

    builder.add_edge(START, "triage")

    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {"retrieve": "retrieve", "clarify": "clarify", "refuse": "refuse"},
    )
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {"generate": "generate", "safe_failure": "safe_failure"},
    )
    builder.add_edge("generate", "verify")
    builder.add_conditional_edges(
        "verify",
        route_after_verification,
        {"finalize": "finalize", "revise": "revise", "safe_failure": "safe_failure"},
    )
    builder.add_edge("revise", "verify")  # the cycle, bounded above

    builder.add_edge("clarify", "finalize")
    builder.add_edge("refuse", "finalize")
    builder.add_edge("safe_failure", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()


class SupportAgent:
    """Public entry point: build once, answer many."""

    def __init__(self, runtime: Runtime | None = None, *, fast: bool = False, device: str | None = None):
        t0 = time.perf_counter()
        self.runtime: Runtime = runtime or build_local_runtime(fast=fast, device=device)
        self.retriever = Retriever(self.runtime)
        self.zero_shot = ZeroShotTriage(self.runtime)
        self.deps = Dependencies(runtime=self.runtime, retriever=self.retriever, zero_shot=self.zero_shot)
        self.graph = build_graph(self.deps)
        self.startup_ms = (time.perf_counter() - t0) * 1000
        log.info("agent ready in %.0f ms", self.startup_ms)

    #: LangGraph's own supervisor: a third, framework-level guarantee that a
    #: malformed graph terminates.
    @property
    def _config(self) -> dict[str, Any]:
        return {"recursion_limit": SETTINGS.max_steps + 6}

    def answer(self, question: str, question_id: str = "ad-hoc") -> dict[str, Any]:
        t0 = time.perf_counter()
        final = self.graph.invoke(new_state(question, question_id), config=self._config)
        return self._build_result(final, question, question_id, (time.perf_counter() - t0) * 1000)

    def answer_stream(self, question: str, question_id: str = "web") -> Iterator[dict[str, Any]]:
        """Same run as `answer`, but yields each node as it completes.

        A question takes 10-40 s on this hardware, so the chat UI needs to show
        real progress rather than an indefinite spinner. `stream_mode="values"`
        hands back the whole merged state after every node; the newly appended
        `node_trace` entries are exactly the nodes that just ran.

        Yields `{"type": "node", ...}` events, then one `{"type": "result", ...}`.
        """
        t0 = time.perf_counter()
        emitted = 0
        final: dict[str, Any] = {}

        for snapshot in self.graph.stream(
            new_state(question, question_id), config=self._config, stream_mode="values"
        ):
            final = snapshot
            trace = snapshot.get("node_trace", [])
            for event in trace[emitted:]:
                yield {"type": "node", "node": event.node, "detail": event.detail,
                       "duration_ms": event.duration_ms}
            emitted = len(trace)

        yield {
            "type": "result",
            "result": self._build_result(final, question, question_id, (time.perf_counter() - t0) * 1000),
        }

    def _build_result(
        self, final: dict[str, Any], question: str, question_id: str, latency_ms: float
    ) -> dict[str, Any]:
        response = final.get("response", {})
        trace = [e.to_dict() for e in final.get("node_trace", [])]
        return {
            "question_id": question_id,
            "question": question,
            "response": response,
            "trace": {
                "path": [e["node"] for e in trace],
                "events": trace,
                "steps": final.get("step_count", 0),
                "revisions": final.get("revision_count", 0),
            },
            "evidence": [e.to_dict() for e in final.get("evidence", [])],
            "verification": final["verification"].to_dict() if final.get("verification") else None,
            "triage_signals": final["triage_signals"].to_dict() if final.get("triage_signals") else None,
            "metrics": {
                "latency_ms": round(latency_ms, 1),
                "models": self.runtime.describe(),
            },
            "raw_generation": final.get("raw_generation", ""),
        }
