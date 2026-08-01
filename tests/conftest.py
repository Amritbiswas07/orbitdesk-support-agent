from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbitdesk_agent.corpus import load_corpus  # noqa: E402
from orbitdesk_agent.graph import SupportAgent  # noqa: E402
from orbitdesk_agent.runtime import StubRuntime  # noqa: E402


def valid_json_response(answer: str, sources: list[str]) -> str:
    return json.dumps({"answer": answer, "sources": sources})


@pytest.fixture(scope="session")
def corpus():
    return load_corpus()


@pytest.fixture
def stub_agent():
    """Build the real graph over the stub runtime.

    Everything under test — nodes, edges, routing functions, verification — is
    the production code path. Only inference is swapped out, which is the point:
    these assertions cannot be broken by a model changing its wording.
    """

    def make(scripted="""{"answer": "placeholder", "sources": []}"""):
        return SupportAgent(runtime=StubRuntime(scripted_response=scripted))

    return make
