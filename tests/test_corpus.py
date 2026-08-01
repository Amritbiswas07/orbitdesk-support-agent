"""Corpus construction and retrieval policy. No generator model involved."""

from __future__ import annotations

from orbitdesk_agent.corpus import (
    escalation_checklist,
    known_source_ids,
    load_knowledge_base,
    load_resolved_cases,
)
from orbitdesk_agent.retrieval import Retriever
from orbitdesk_agent.runtime import StubRuntime


class TestCorpus:
    def test_all_ten_documents_are_loaded(self, corpus):
        kb_ids = {c.source_id for c in corpus if c.kind == "knowledge_base"}
        assert kb_ids == {f"KB-{i:03d}" for i in range(1, 11)}

    def test_documents_are_split_into_multiple_passages(self):
        chunks = load_knowledge_base()
        by_doc: dict[str, int] = {}
        for chunk in chunks:
            by_doc[chunk.source_id] = by_doc.get(chunk.source_id, 0) + 1
        assert all(count >= 2 for count in by_doc.values()), by_doc

    def test_passage_ids_are_unique_and_stable(self, corpus):
        ids = [c.passage_id for c in corpus]
        assert len(ids) == len(set(ids))
        assert any(pid.startswith("KB-004#") for pid in ids)

    def test_all_eight_cases_are_loaded(self):
        cases = load_resolved_cases()
        assert len(cases) == 8
        assert {c.source_id for c in cases} >= {"CASE-1041", "CASE-0914", "CASE-1103"}

    def test_superseded_case_keeps_its_status(self):
        case = next(c for c in load_resolved_cases() if c.source_id == "CASE-0914")
        assert case.status == "superseded"
        assert "SUPERSEDED" in case.text

    def test_known_ids_cover_both_kinds(self):
        ids = known_source_ids()
        assert "KB-001" in ids and "CASE-1041" in ids


class TestEscalationChecklist:
    """The escalation lists are read out of KB-008 rather than hardcoded, so that
    editing the document changes the output."""

    def test_both_lists_are_extracted(self):
        collect, never = escalation_checklist()
        assert len(collect) >= 6
        assert len(never) >= 5

    def test_collect_list_matches_the_document(self):
        collect, _ = escalation_checklist()
        assert "Workspace ID" in collect
        assert any("error code" in item.lower() for item in collect)

    def test_never_list_covers_the_secrets(self):
        _, never = escalation_checklist()
        lowered = [item.lower() for item in never]
        for forbidden in ("password", "secret", "token", "cookie"):
            assert any(forbidden in item for item in lowered), forbidden


class TestRetrievalPolicy:
    def test_superseded_material_is_never_citable(self):
        """CASE-0914 ranks well for token-level API queries under the stub, which
        makes this the right place to prove the policy layer removes it."""
        retriever = Retriever(StubRuntime())
        result = retriever.retrieve("Analyst personal API token for a script")
        assert all(e.citable for e in result.evidence)
        assert all(e.source_id != "CASE-0914" for e in result.evidence)

    def test_superseded_hits_are_still_reported(self):
        retriever = Retriever(StubRuntime())
        result = retriever.retrieve("Analyst opened Profile Personal token linked to their user account")
        assert any(e.source_id == "CASE-0914" for e in result.superseded_hits)

    def test_knowledge_base_outranks_a_case_at_equal_relevance(self):
        retriever = Retriever(StubRuntime())
        result = retriever.retrieve("Only Owners and Admins can create or revoke API credentials")
        assert result.evidence
        assert result.evidence[0].kind == "knowledge_base"

    def test_unrelated_query_returns_no_evidence(self):
        """Drives the safe-failure route: nothing clears the score threshold."""
        retriever = Retriever(StubRuntime())
        result = retriever.retrieve("photosynthesis chlorophyll thylakoid membrane stroma")
        assert result.is_empty
