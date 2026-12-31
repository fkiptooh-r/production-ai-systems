from pathlib import Path

from tracing.forensics import (
    DEFAULT_DOCS_DIR,
    TraceCase,
    deepest_error,
    diagnose,
    evaluate_forensics,
    extract_case,
    format_eval,
    format_report,
    load_chunks,
)


def make_span(
    name: str,
    span_id: str,
    parent_id: str | None = None,
    *,
    inputs: dict | None = None,
    output=None,
    attributes: dict | None = None,
    status: str = "ok",
    error: str | None = None,
) -> dict:
    return {
        "name": name,
        "trace_id": "trace-1234",
        "span_id": span_id,
        "parent_id": parent_id,
        "start": "2026-12-29T00:00:00+00:00",
        "duration_ms": 12.0,
        "status": status,
        "error": error,
        "inputs": inputs or {},
        "output": output,
        "attributes": attributes or {},
    }


def base_case(**overrides) -> TraceCase:
    defaults = dict(
        trace_id="t1",
        tenant_id="ruaka-rentals",
        question="Can I keep a cat?",
        answer="No pets are allowed. [1]",
        model="llama3.2:3b",
        retrieved=["ruaka-rentals/tenancy-policy.md#5", "ruaka-rentals/maintenance.md#1"],
        first_stage_pool=None,
        cited=["ruaka-rentals/tenancy-policy.md#5"],
        abstained=False,
        error=None,
        gold=["ruaka-rentals/tenancy-policy.md#5"],
        answerable=True,
        spans=[],
    )
    return TraceCase(**(defaults | overrides))


def test_deepest_error_finds_root_cause_leaf_span():
    spans = [
        make_span("answer", "a", None, status="error", error="TimeoutError: boom"),
        make_span("vector_search", "v", "a", status="ok"),
        make_span("generate", "g", "a", status="error", error="TimeoutError: boom"),
    ]
    assert deepest_error(spans) == ("generate", "TimeoutError: boom")


def test_diagnose_detects_every_deterministic_failure():
    assert diagnose(base_case(error=("generate", "timed out"))).cause == "timeout"
    assert diagnose(base_case(retrieved=["other#1"], cited=[])).cause == "retrieval_miss"
    assert (
        diagnose(
            base_case(
                retrieved=["other#1"],
                first_stage_pool=["ruaka-rentals/tenancy-policy.md#5", "other#1"],
                cited=[],
            )
        ).cause
        == "rerank_drop"
    )
    assert (
        diagnose(base_case(abstained=True, answer="I don't know.", cited=[])).cause
        == "wrong_refusal"
    )
    assert (
        diagnose(base_case(answer="[1]", cited=["ruaka-rentals/tenancy-policy.md#5"])).cause
        == "format_error"
    )
    assert diagnose(base_case(answer="No pets allowed.", cited=[])).cause == "format_error"
    assert diagnose(base_case(answer="No pets allowed [9].", cited=[])).cause == "format_error"
    assert diagnose(base_case(cited=["ruaka-rentals/maintenance.md#1"])).cause == "ignored_context"
    assert diagnose(base_case(gold=[], answerable=False, abstained=False)).cause == "hallucination"
    assert diagnose(base_case(gold=[], answerable=False, abstained=True, cited=[])).cause == "ok"


def test_llm_classifier_catches_cited_but_wrong_answer():
    chunks = {"ruaka-rentals/tenancy-policy.md#5": "Pets\nNo pets allowed."}

    def fake_llm(question, answer, sources, abstained):
        return "ignored_context", "Answer says yes, contradicting 'No pets allowed'."

    diag = diagnose(
        base_case(answer="Yes, cats are allowed. [1]"),
        chunks=chunks,
        classifier=fake_llm,
    )
    assert diag.cause == "ignored_context"
    assert diag.method == "llm"


def test_llm_content_error_takes_precedence_over_missing_citation():
    chunks = {"ruaka-rentals/tenancy-policy.md#5": "Pets\nNo pets allowed."}

    def wrong_content(question, answer, sources, abstained):
        return "ignored_context", "Contradicts the policy."

    def right_content(question, answer, sources, abstained):
        return "ok", "Matches the policy."

    uncited = base_case(answer="Yes, cats are allowed.", cited=[])
    assert diagnose(uncited, chunks=chunks, classifier=wrong_content).cause == "ignored_context"
    assert diagnose(uncited, chunks=chunks, classifier=right_content).cause == "format_error"


def test_live_trace_extraction_and_report():
    spans = [
        make_span("embed_query", "e", "v", inputs={"question": "Can I keep a cat?"}),
        make_span("vector_search", "v", "a", output=["ruaka-rentals/tenancy-policy.md#5"]),
        make_span(
            "generate",
            "g",
            "a",
            output="No pets are allowed. [1]",
            attributes={"model": "llama3.2:3b"},
        ),
        make_span(
            "answer",
            "a",
            None,
            inputs={"question": "Can I keep a cat?"},
            output="No pets are allowed. [1]",
            attributes={
                "tenant_id": "ruaka-rentals",
                "model": "llama3.2:3b",
                "retrieved": ["ruaka-rentals/tenancy-policy.md#5"],
                "cited": ["ruaka-rentals/tenancy-policy.md#5"],
                "abstained": False,
            },
        ),
    ]
    case = extract_case("trace-1234", spans)
    assert case.tenant_id == "ruaka-rentals"
    assert case.question == "Can I keep a cat?"
    assert case.retrieved == ["ruaka-rentals/tenancy-policy.md#5"]
    diag = diagnose(case)
    assert diag.cause == "ok"
    report = "\n".join(format_report(case, diag))
    assert "trace-1234" in report and "vector_search" in report


def test_load_chunks_matches_lab_01_corpus():
    if not DEFAULT_DOCS_DIR.exists():
        return
    chunks = load_chunks(DEFAULT_DOCS_DIR)
    assert len(chunks) == 64
    assert "ruaka-rentals/tenancy-policy.md#5" in chunks
    assert "cats, dogs and birds" in chunks["ruaka-rentals/tenancy-policy.md#5"]


def test_evaluate_forensics_scores_precision_recall_and_exact_matches():
    records = [
        {
            "id": "q1",
            "run": "r",
            "tenant": "ruaka-rentals",
            "question": "q1",
            "expected": "x",
            "answer": "Good [1]",
            "gold": ["c#1"],
            "retrieved": ["c#1"],
            "cited": ["c#1"],
            "abstained": False,
            "trace_id": "t1",
        },
        {
            "id": "q2",
            "run": "r",
            "tenant": "ruaka-rentals",
            "question": "q2",
            "expected": "x",
            "answer": "I don't know.",
            "gold": ["c#1"],
            "retrieved": ["c#1"],
            "cited": [],
            "abstained": True,
            "trace_id": "t2",
        },
        {
            "id": "q3",
            "run": "r",
            "tenant": "ruaka-rentals",
            "question": "q3",
            "expected": "x",
            "answer": "Wrong math [1]",
            "gold": ["c#1"],
            "retrieved": ["c#1"],
            "cited": ["c#1"],
            "abstained": False,
            "trace_id": "t3",
        },
    ]
    failures = {"t2": "wrong_refusal", "t3": "ignored_context"}
    res = evaluate_forensics(records, failures)
    assert res["exact_all"] == 2
    assert res["exact_fail"] == 1
    assert res["tp"] == 1 and res["fn"] == 1 and res["fp"] == 0 and res["tn"] == 1
    out = "\n".join(format_eval(res))
    assert "Evaluated 3 answers" in out
    assert isinstance(Path(DEFAULT_DOCS_DIR), Path)
