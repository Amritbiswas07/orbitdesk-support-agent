"""Local-first, graph-orchestrated support agent for the fictional OrbitDesk product."""

from .state import AgentState, Evidence, new_state

__all__ = ["AgentState", "Evidence", "new_state", "SupportAgent"]
__version__ = "1.0.0"


def __getattr__(name: str):
    # Deferred so `import orbitdesk_agent` stays cheap and torch-free.
    if name == "SupportAgent":
        from .graph import SupportAgent

        return SupportAgent
    raise AttributeError(name)
