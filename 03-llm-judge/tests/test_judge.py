import json

import pytest
from shared.llm import ChatResult

from judge.judge import (
    JudgeError,
    build_judge_messages,
    cohens_kappa,
    format_score,
    judge_one,
    load_predictions,
    score_predictions,
)
from judge.rubric import RubricJudgement


def fake_chat(payload: dict, *, in_tok: int = 400, out_tok: int = 100, secs: float = 1.5):
    def _chat(messages, *, model, response_format, options):
        assert options == {"temperature": 0}
        assert response_format == RubricJudgement.model_json_schema()
        return ChatResult(
            text=json.dumps(payload),
            input_tokens=in_tok,
            output_tokens=out_tok,
            seconds=secs,
        )

    return _chat


def test_judge_one_parses_structured_output_and_estimates_cost():
    payload = {
        "grounded": {"reason": "Matches deposit rule in [1].", "passed": True},
        "answers_question": {"reason": "Directly answers the question.", "passed": True},
        "valid_citation": {"reason": "Cites [1] accurately.", "passed": True},
        "correct_refusal": {"reason": "Answerable, so did not abstain.", "passed": True},
    }
    outcome = judge_one(
        "r:q1",
        "How much is the deposit?",
        "Two months' rent [1].",
        [("nyumba-homes/tenancy-policy.md#1", "Deposit is two months' rent.")],
        chat=fake_chat(payload),
    )
    assert outcome.judgement.overall_passed is True
    assert outcome.judgement.label == "pass"
    assert outcome.cost_usd_hosted > 0
    rec = outcome.to_record({"split": "dev", "label": "pass", "why": "Good"})
    assert rec["predicted"] == "pass" and rec["human_label"] == "pass"


def test_judge_one_fails_overall_when_any_criterion_fails():
    payload = {
        "grounded": {"reason": "Fact matches [1].", "passed": True},
        "answers_question": {"reason": "Answers clearly.", "passed": True},
        "valid_citation": {"reason": "No [n] citation marker present.", "passed": False},
        "correct_refusal": {"reason": "Did not refuse.", "passed": True},
    }
    outcome = judge_one(
        "r:q2",
        "When can I view?",
        "Monday to Friday.",
        [("pwani-lettings/viewings-and-applications.md#0", "Monday to Friday.")],
        chat=fake_chat(payload),
    )
    assert outcome.judgement.overall_passed is False
    assert outcome.judgement.label == "fail"
    assert outcome.judgement.failed_criteria == ["valid_citation"]


def test_judge_one_raises_judge_error_on_invalid_json():
    def bad_chat(*args, **kwargs):
        return ChatResult(text="not json at all", input_tokens=10, output_tokens=3, seconds=0.1)

    with pytest.raises(JudgeError):
        judge_one("r:q3", "Q?", "A.", [], chat=bad_chat)


def test_build_judge_messages_numbers_sources_and_handles_empty():
    msgs = build_judge_messages("Q?", "A.", [("a#1", "Text 1"), ("b#2", "Text 2")])
    assert "[1] (a#1)" in msgs[1]["content"]
    assert "[2] (b#2)" in msgs[1]["content"]
    empty_msgs = build_judge_messages("Q?", "I don't know.", [])
    assert "(no chunks retrieved)" in empty_msgs[1]["content"]


def test_score_predictions_computes_agreement_precision_recall_and_kappa():
    rows = [
        {"example_id": "1", "label": "fail", "why": "wrong", "kind": "numeric"},
        {"example_id": "2", "label": "fail", "why": "no cite", "kind": "conditional"},
        {"example_id": "3", "label": "pass", "why": "ok", "kind": "direct"},
        {"example_id": "4", "label": "pass", "why": "ok", "kind": "direct"},
    ]
    preds = [
        {
            "example_id": "1",
            "predicted": "fail",
            "failed_criteria": ["grounded"],
            "cost_usd_hosted": 0.002,
            "seconds": 10.0,
        },
        {
            "example_id": "2",
            "predicted": "pass",
            "failed_criteria": [],
            "cost_usd_hosted": 0.002,
            "seconds": 12.0,
        },
        {
            "example_id": "3",
            "predicted": "fail",
            "failed_criteria": ["grounded"],
            "cost_usd_hosted": 0.002,
            "seconds": 8.0,
        },
        {
            "example_id": "4",
            "predicted": "pass",
            "failed_criteria": [],
            "cost_usd_hosted": 0.002,
            "seconds": 9.0,
        },
    ]
    res = score_predictions(rows, preds)
    assert (res["tp"], res["fp"], res["fn"], res["tn"]) == (1, 1, 1, 1)
    assert res["agreement"] == 0.5
    assert res["fail_precision"] == 0.5
    assert res["fail_recall"] == 0.5
    assert abs(res["kappa"] - 0.0) < 1e-9
    assert res["cost_per_100_hosted"] == 0.2
    assert len(res["misses"]) == 2
    text = "\n".join(format_score(res, show_misses=5))
    assert "Cohen's kappa" in text
    assert "[FN]" in text and "[FP]" in text


def test_cohens_kappa_perfect_agreement():
    assert cohens_kappa(10, 0, 0, 10) == 1.0


def test_load_predictions_handles_missing_and_jsonl(tmp_path):
    missing = tmp_path / "none.jsonl"
    assert load_predictions(missing) == []
    out = tmp_path / "run.jsonl"
    out.write_text('{"example_id": "a", "predicted": "pass"}\n\n', encoding="utf-8")
    assert load_predictions(out) == [{"example_id": "a", "predicted": "pass"}]
