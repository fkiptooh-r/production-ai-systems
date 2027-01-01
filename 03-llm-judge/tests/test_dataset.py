import json

from judge.dataset import (
    DEFAULT_DOCS_DIR,
    DEFAULT_FAILURES_FILE,
    LABELS_FILE,
    assign_grouped_splits,
    load_chunks,
    load_labels,
    summarize,
    validate_dataset,
)


def test_committed_ground_truth_dataset_is_valid_and_balanced():
    rows = load_labels(LABELS_FILE)
    assert len(rows) == 100
    assert validate_dataset(rows) == []

    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    assert len(dev) == 70
    assert len(test) == 30

    # Zero question leakage between dev and held-out test
    dev_qs = {(r["tenant"], r["question_id"]) for r in dev}
    test_qs = {(r["tenant"], r["question_id"]) for r in test}
    assert dev_qs.isdisjoint(test_qs)

    # Both splits keep a balanced ~40-50% fail ratio
    dev_fail_rate = sum(r["label"] == "fail" for r in dev) / len(dev)
    test_fail_rate = sum(r["label"] == "fail" for r in test) / len(test)
    assert 0.35 <= dev_fail_rate <= 0.55
    assert 0.35 <= test_fail_rate <= 0.55


def test_all_m4_failures_are_preserved_as_fail():
    if not DEFAULT_FAILURES_FILE.exists():
        return
    m4_ids = {
        json.loads(line)["trace_id"]
        for line in DEFAULT_FAILURES_FILE.read_text("utf-8").splitlines()
        if line.strip()
    }
    by_trace = {r["trace_id"]: r for r in load_labels(LABELS_FILE) if r.get("trace_id")}
    assert m4_ids.issubset(by_trace.keys())
    for tid in m4_ids:
        assert by_trace[tid]["label"] == "fail"


def test_retrieved_chunks_exist_in_lab_01_corpus():
    if not DEFAULT_DOCS_DIR.exists():
        return
    chunks = load_chunks(DEFAULT_DOCS_DIR)
    assert len(chunks) == 64
    for r in load_labels(LABELS_FILE):
        for cid in r["retrieved"]:
            assert cid in chunks, f"Missing chunk {cid} for {r['example_id']}"


def test_assign_grouped_splits_prevents_question_leakage():
    rows = []
    for q in range(10):
        for run in ("a", "b"):
            rows.append(
                {
                    "example_id": f"{run}:q{q}",
                    "tenant": "t",
                    "question_id": f"q{q}",
                    "label": "fail" if q % 2 == 0 else "pass",
                    "why": "reason",
                }
            )
    split = assign_grouped_splits(rows, test_size=6)
    assert sum(r["split"] == "test" for r in split) == 6
    dev_qs = {r["question_id"] for r in split if r["split"] == "dev"}
    test_qs = {r["question_id"] for r in split if r["split"] == "test"}
    assert dev_qs.isdisjoint(test_qs)


def test_validate_dataset_catches_leakage_and_missing_critique():
    bad = [
        {
            "example_id": "a:q1",
            "tenant": "t",
            "question_id": "q1",
            "label": "pass",
            "why": "",
            "split": "dev",
        },
        {
            "example_id": "b:q1",
            "tenant": "t",
            "question_id": "q1",
            "label": "maybe",
            "why": "ok",
            "split": "test",
        },
    ]
    errs = validate_dataset(bad)
    assert any("missing one-sentence" in e for e in errs)
    assert any("invalid label" in e for e in errs)
    assert any("question leakage" in e for e in errs)


def test_summarize_renders_split_and_leakage_lines():
    out = "\n".join(summarize(load_labels(LABELS_FILE)))
    assert "Ground-truth dataset: 100 outputs" in out
    assert "Question leakage (dev ∩ test): 0 unique questions" in out
