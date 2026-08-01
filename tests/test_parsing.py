"""Generator-output parsing.

Every string in this file is a shape a 1.5B model actually produced during
development. Parsing is the least glamorous part of the system and the one most
likely to silently corrupt an otherwise correct answer, so it gets its own
regression suite.
"""

from __future__ import annotations

from orbitdesk_agent.nodes import _parse_generation


class TestWellFormed:
    def test_plain_json(self):
        answer, ids = _parse_generation('{"answer": "Only Owners can do that.", "sources": ["KB-005"]}')
        assert answer == "Only Owners can do that."
        assert ids == ["KB-005"]

    def test_fenced_json(self):
        raw = '```json\n{"answer": "Resave the schedule.", "sources": ["KB-003", "KB-004"]}\n```'
        answer, ids = _parse_generation(raw)
        assert answer == "Resave the schedule."
        assert ids == ["KB-003", "KB-004"]

    def test_json_with_trailing_prose(self):
        raw = 'Here is my response:\n{"answer": "Ask an Admin.", "sources": ["KB-002"]}\nHope that helps!'
        answer, ids = _parse_generation(raw)
        assert answer == "Ask an Admin."
        assert ids == ["KB-002"]

    def test_sources_as_objects(self):
        raw = '{"answer": "Check run history.", "sources": [{"source_id": "KB-004", "passage": "x"}]}'
        answer, ids = _parse_generation(raw)
        assert ids == ["KB-004"]


class TestMalformed:
    def test_unescaped_newlines_inside_the_answer_string(self):
        """The most common real failure: a bulleted answer with literal newlines,
        which makes the JSON invalid while the structure is otherwise perfect."""
        raw = '{"answer": "Collect the following:\n- Workspace ID\n- Run IDs", "sources": ["KB-008"]}'
        answer, ids = _parse_generation(raw)
        assert "Workspace ID" in answer
        assert "Run IDs" in answer
        assert ids == ["KB-008"]
        assert '"answer"' not in answer  # the JSON envelope must not leak through

    def test_truncated_object_still_yields_the_answer(self):
        raw = '{"answer": "Escalate to the Rendering team and collect the schedule ID'
        answer, _ = _parse_generation(raw)
        assert "Rendering team" in answer
        assert not answer.startswith("{")

    def test_duplicate_answer_key_prefers_the_longer_value(self):
        raw = (
            '{"answer": "Short.",\n"answer": "Collect the workspace ID, dashboard ID, schedule ID, '
            'run IDs and timestamps before escalating.", "sources": ["KB-008"]}'
        )
        answer, ids = _parse_generation(raw)
        assert "workspace ID" in answer
        assert "sources" not in answer
        assert ids == ["KB-008"]

    def test_bare_prose_with_bracket_citations(self):
        raw = "A Viewer cannot create API credentials [KB-002]. Ask an Admin [KB-005]."
        answer, ids = _parse_generation(raw)
        assert answer.startswith("A Viewer cannot")
        assert ids == ["KB-002", "KB-005"]

    def test_empty_output_does_not_crash(self):
        answer, ids = _parse_generation("")
        assert answer == ""
        assert ids == []
