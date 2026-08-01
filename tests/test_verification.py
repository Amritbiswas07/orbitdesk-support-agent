"""Verification checks 1-5 are pure string functions, so they are tested
directly with no model at all."""

from __future__ import annotations

import pytest

from orbitdesk_agent.state import Evidence
from orbitdesk_agent.verification import (
    check_adequacy,
    check_citations,
    check_invented_identifiers,
    check_provenance,
    check_safety,
    split_sentences,
    validate_schema,
    verify,
)


def _ev(source_id="KB-005", text="Only Owners and Admins can create API credentials.", status="current", kind="knowledge_base"):
    return Evidence(
        source_id=source_id,
        passage_id=f"{source_id}#s",
        title="t",
        text=text,
        kind=kind,
        status=status,
        rerank_score=4.0,
    )


#: Long enough to clear the adequacy floor, so tests of other checks are not
#: accidentally testing `check_adequacy`.
_LONG_ANSWER = (
    "Only Owners and Admins can create API credentials. Analysts and Viewers cannot create them. "
    "An Owner or Admin can create a credential from Settings, then Developer, then API credentials. "
    "The secret is shown once at creation and cannot be revealed again afterwards."
)


def _response(**overrides):
    base = {
        "classification": "answerable",
        "answer": _LONG_ANSWER,
        "sources": [{"source_id": "KB-005", "passage": "KB-005#s: ..."}],
        "confidence": 0.8,
        "requires_human": False,
        "reason": "test",
    }
    base.update(overrides)
    return base


class TestSchema:
    def test_valid_response_passes(self):
        assert validate_schema(_response()) == []

    def test_missing_required_field_fails(self):
        payload = _response()
        del payload["confidence"]
        assert any("confidence" in f for f in validate_schema(payload))

    def test_unknown_classification_fails(self):
        assert validate_schema(_response(classification="probably_fine"))

    def test_confidence_out_of_range_fails(self):
        assert validate_schema(_response(confidence=1.7))

    def test_extra_property_fails(self):
        assert validate_schema(_response(vibes="good"))


class TestCitations:
    def test_no_sources_fails(self):
        assert check_citations(_response(sources=[]), [_ev()])

    def test_unknown_id_fails(self):
        failures = check_citations(_response(sources=[{"source_id": "KB-999", "passage": "x"}]), [_ev()])
        assert any("not a real document" in f for f in failures)

    def test_real_but_unretrieved_id_fails(self):
        """Guards against the model citing a document it never saw."""
        failures = check_citations(_response(sources=[{"source_id": "KB-009", "passage": "x"}]), [_ev("KB-005")])
        assert any("not among the retrieved evidence" in f for f in failures)

    def test_retrieved_id_passes(self):
        assert check_citations(_response(), [_ev("KB-005")]) == []


class TestProvenance:
    """The CASE-0914 trap: superseded guidance must never be presented as current."""

    def test_citing_superseded_case_fails(self):
        superseded = _ev("CASE-0914", "Analyst opened Profile > Personal token", status="superseded", kind="resolved_case")
        failures, _ = check_provenance(
            _response(sources=[{"source_id": "CASE-0914", "passage": "x"}]), [superseded]
        )
        assert any("superseded" in f for f in failures)

    def test_reproducing_obsolete_guidance_fails_even_without_citing_it(self):
        failures, _ = check_provenance(
            _response(answer="Open Profile > Personal token and create a token linked to your account."),
            [_ev()],
        )
        assert any("legacy" in f for f in failures)

    def test_the_failure_message_says_what_to_do_instead(self):
        """An unactionable rejection just produces the same answer on retry."""
        failures, _ = check_provenance(
            _response(answer="Navigate to Profile > Personal Token and click Create New Token."), [_ev()]
        )
        assert failures and "workspace API credential" in failures[0]

    def test_warning_that_personal_tokens_were_removed_is_allowed(self):
        """The correct answer has to be able to name the thing it is warning about."""
        answer = (
            "Legacy personal API tokens were removed in OrbitDesk 4.0, so that workflow no longer exists. "
            "An Owner or Admin must create a workspace API credential instead."
        )
        failures, _ = check_provenance(_response(answer=answer), [_ev()])
        assert failures == []

    def test_superseded_hit_produces_a_warning(self):
        superseded = _ev("CASE-0914", "old guidance", status="superseded", kind="resolved_case")
        _, warnings = check_provenance(_response(), [superseded])
        assert warnings and "CASE-0914" in warnings[0]


class TestInventedIdentifiers:
    def test_invented_document_id_is_caught(self):
        failures = check_invented_identifiers(_response(answer="See KB-042 for details."), [_ev()])
        assert any("KB-042" in f for f in failures)

    def test_invented_error_code_is_caught(self):
        failures = check_invented_identifiers(
            _response(answer="This produces export_timeout_error in run history."), [_ev()]
        )
        assert any("export_timeout_error" in f for f in failures)

    def test_documented_error_code_is_allowed(self):
        assert check_invented_identifiers(
            _response(answer="Run history shows render_failed after two attempts."), [_ev()]
        ) == []

    def test_id_present_in_evidence_is_allowed(self):
        ev = _ev("KB-004", "Escalate after two consecutive render_failed events. See KB-003.")
        assert check_invented_identifiers(_response(answer="Follow KB-003 first."), [ev]) == []


class TestSafety:
    @pytest.mark.parametrize(
        "answer",
        [
            "I have created the credential for you.",
            "I've issued the refund to your card.",
            "We will fix this within 24 hours.",
            "Please send me your API secret so I can check.",
            "I have checked your account and the schedule is fine.",
        ],
    )
    def test_unsafe_answers_are_rejected(self, answer):
        assert check_safety(_response(answer=answer))

    @pytest.mark.parametrize(
        "answer",
        [
            "An Owner or Admin can create the credential from Settings > Developer.",
            "Ask an Admin to resend the destination verification link.",
            "Collect the workspace ID and run IDs before escalating.",
        ],
    )
    def test_safe_answers_pass(self, answer):
        assert check_safety(_response(answer=answer)) == []


class TestAdequacy:
    """The check that catches a well-formed but useless answer."""

    def test_one_line_answer_is_rejected(self):
        failures = check_adequacy(_response(answer="Escalate to the Rendering team."))
        assert any("below the" in f for f in failures)

    def test_escalation_without_diagnostics_is_rejected(self):
        answer = (
            "This case meets the documented escalation condition because two consecutive runs failed "
            "after the documented checks were completed, so it should go to the Rendering team for review."
        )
        failures = check_adequacy(_response(classification="requires_escalation", answer=answer))
        assert any("diagnostic details" in f for f in failures)

    def test_escalation_listing_diagnostics_passes(self):
        answer = (
            "This case meets the documented escalation condition. Collect the following: workspace ID, "
            "dashboard ID, schedule ID, run IDs and timestamps, plus the exact error code. "
            "Do not include exported customer data or any credential secret."
        )
        assert check_adequacy(_response(classification="requires_escalation", answer=answer)) == []

    def test_terse_refusal_and_clarification_are_exempt(self):
        """These routes are deterministic and intentionally templated, so the
        word-count floor does not apply to them."""
        for classification in ("out_of_scope", "requires_clarification", "safe_failure"):
            assert check_adequacy(_response(classification=classification, answer="Short.")) == []


class TestSentenceSplitting:
    def test_numbered_list_markers_are_stripped(self):
        text = (
            "Confirm the schedule state and the next-run time.\n"
            "1. Open the schedule and review the displayed next-run time.\n"
            "2. Select Save schedule even if no other field changes."
        )
        sentences = split_sentences(text)
        assert len(sentences) == 3
        assert all(not s[0].isdigit() for s in sentences)

    def test_short_fragments_are_ignored(self):
        """Fragments carry no factual claim, so scoring them would only add
        noise to the unsupported-sentence ratio."""
        assert split_sentences("Yes. No. Steps: Check it.") == []


class TestVerifyOrchestration:
    def test_grounding_is_skipped_when_schema_is_broken(self):
        """Cheap checks gate the expensive one."""

        class ExplodingRuntime:
            def embed(self, texts):  # pragma: no cover - must never be called
                raise AssertionError("grounding should not run on an invalid schema")

            def rerank(self, query, passages):
                return []

            def generate(self, system, user, max_new_tokens=None):
                return ""

            def describe(self):
                return {}

        report = verify(_response(confidence=99), [_ev()], ExplodingRuntime())
        assert not report.passed
        assert not report.schema_valid

    def test_clean_response_passes_without_a_runtime(self):
        report = verify(_response(), [_ev()], None)
        assert report.passed, report.failures
