import pytest
from pydantic import ValidationError

from judge.dataset import LABELS_FILE, load_labels
from judge.rubric import (
    CRITERION_IDS,
    RUBRIC,
    CriterionCheck,
    RubricJudgement,
    audit_dev_coverage,
    expected_failed_criteria,
    format_rubric_report,
    render_prompt_rubric,
)


def ok_check(reason: str = "Supported by [1].") -> CriterionCheck:
    return CriterionCheck(reason=reason, passed=True)


def fail_check(reason: str = "Contradicts [1].") -> CriterionCheck:
    return CriterionCheck(reason=reason, passed=False)


def test_rubric_has_four_unique_binary_criteria():
    assert len(RUBRIC) == 4
    assert len(set(CRITERION_IDS)) == 4
    assert CRITERION_IDS == ("grounded", "answers_question", "valid_citation", "correct_refusal")


def test_judgement_overall_passes_iff_every_criterion_passes():
    passing = RubricJudgement(
        grounded=ok_check(),
        answers_question=ok_check(),
        valid_citation=ok_check(),
        correct_refusal=ok_check(),
    )
    assert passing.overall_passed is True
    assert passing.label == "pass"
    assert passing.failed_criteria == []

    failing = RubricJudgement(
        grounded=ok_check(),
        answers_question=ok_check(),
        valid_citation=fail_check("No [n] citation."),
        correct_refusal=ok_check(),
    )
    assert failing.overall_passed is False
    assert failing.label == "fail"
    assert failing.failed_criteria == ["valid_citation"]


def test_json_schema_requires_every_field_and_orders_reason_before_passed():
    schema = RubricJudgement.model_json_schema()
    assert set(schema["required"]) == set(CRITERION_IDS)
    assert schema.get("additionalProperties") is False

    check_schema = schema["$defs"]["CriterionCheck"]
    assert check_schema["required"] == ["reason", "passed"]
    assert list(check_schema["properties"].keys()) == ["reason", "passed"]
    assert check_schema.get("additionalProperties") is False


def test_judgement_rejects_omitted_or_extra_fields():
    with pytest.raises(ValidationError):
        RubricJudgement.model_validate(
            {
                "grounded": {"reason": "ok", "passed": True},
                # missing other 3 criteria
            }
        )
    with pytest.raises(ValidationError):
        CriterionCheck.model_validate({"reason": "ok", "passed": True, "score": 9})


def test_rubric_covers_every_dev_failure_critique():
    rows = load_labels(LABELS_FILE)
    audit = audit_dev_coverage(rows)
    assert audit["dev_failures"] == 31
    assert audit["covered"] == 31
    assert audit["uncovered"] == []
    # Every single criterion catches multiple real failures in dev
    for cid, count in audit["by_criterion"].items():
        assert count > 0, f"Criterion {cid} never fires on dev failures"


def test_expected_failed_criteria_handles_multi_failure_examples():
    row = {
        "label": "fail",
        "m4_category": "ignored_context",
        "why": "Opens with 'Yes' contradicting the chunk, and no citation.",
    }
    assert expected_failed_criteria(row) == ["grounded", "answers_question", "valid_citation"]


def test_prompt_and_report_render_cleanly():
    prompt_txt = render_prompt_rubric()
    for cid in CRITERION_IDS:
        assert cid in prompt_txt
    report = "\n".join(format_rubric_report(audit_dev_coverage(load_labels(LABELS_FILE))))
    assert "31/31 (100%)" in report
