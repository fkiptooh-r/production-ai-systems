import json

from tracing.dashboard import (
    build_metrics,
    load_trace_files,
    normalize_langfuse_observation,
    render_html,
    render_text,
)


def make_span(
    trace_id: str,
    span_id: str,
    name: str,
    *,
    parent_id: str | None = None,
    start: str = "2026-12-29T10:00:00+00:00",
    duration_ms: float = 100.0,
    status: str = "ok",
    error: str | None = None,
    attributes: dict | None = None,
) -> dict:
    return {
        "name": name,
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_id": parent_id,
        "start": start,
        "duration_ms": duration_ms,
        "status": status,
        "error": error,
        "inputs": {},
        "output": None,
        "attributes": attributes or {},
    }


def test_daily_tenant_cost_and_error_rates():
    traces = {
        "t1": [
            make_span(
                "t1",
                "s1",
                "answer",
                start="2026-12-28T09:00:00+00:00",
                duration_ms=1000.0,
                attributes={"tenant_id": "ruaka-rentals"},
            ),
            make_span(
                "t1",
                "s2",
                "generate",
                parent_id="s1",
                start="2026-12-28T09:00:00+00:00",
                duration_ms=900.0,
                attributes={
                    "tenant_id": "ruaka-rentals",
                    "tokens_in": 300,
                    "tokens_out": 50,
                    "cost_usd": 0.0,
                    "cost_usd_hosted": 0.00165,
                },
            ),
        ],
        "t2": [
            make_span(
                "t2",
                "s3",
                "answer",
                start="2026-12-28T11:00:00+00:00",
                duration_ms=50.0,
                status="error",
                error="TimeoutError",
                attributes={"tenant_id": "ruaka-rentals"},
            ),
            make_span(
                "t2",
                "s4",
                "generate",
                parent_id="s3",
                start="2026-12-28T11:00:00+00:00",
                duration_ms=45.0,
                status="error",
                error="TimeoutError",
                attributes={"tenant_id": "ruaka-rentals"},
            ),
        ],
        "t3": [
            make_span(
                "t3",
                "s5",
                "answer",
                start="2026-12-29T08:00:00+00:00",
                duration_ms=500.0,
                attributes={"tenant_id": "pwani-lettings"},
            ),
            make_span(
                "t3",
                "s6",
                "generate",
                parent_id="s5",
                start="2026-12-29T08:00:00+00:00",
                duration_ms=400.0,
                attributes={
                    "tenant_id": "pwani-lettings",
                    "tokens_in": 200,
                    "tokens_out": 20,
                    "cost_usd": 0.0,
                    "cost_usd_hosted": 0.0009,
                },
            ),
        ],
    }
    failures = [
        {"tenant": "ruaka-rentals", "label": "ignored_context"},
        {"tenant": "ruaka-rentals", "label": "wrong_refusal"},
        {"tenant": "pwani-lettings", "label": "ignored_context"},
    ]
    m = build_metrics(traces, failures, total_evaluated=10)

    assert m["overview"]["traces"] == 3
    assert m["overview"]["error_traces"] == 1
    assert abs(m["overview"]["trace_error_rate"] - (1 / 3)) < 1e-6
    assert m["overview"]["tokens_in"] == 500
    assert m["overview"]["tokens_out"] == 70
    assert m["overview"]["date_start"] == "2026-12-28"
    assert m["overview"]["date_end"] == "2026-12-29"

    daily = {(r["day"], r["tenant"]): r for r in m["daily_tenant_cost"]}
    ruaka = daily[("2026-12-28", "ruaka-rentals")]
    assert ruaka["requests"] == 2
    assert ruaka["errors"] == 1
    assert ruaka["error_rate"] == 0.5
    assert ruaka["cost_usd_hosted"] == 0.00165

    pwani = daily[("2026-12-29", "pwani-lettings")]
    assert pwani["requests"] == 1 and pwani["errors"] == 0

    steps = {s["step"]: s for s in m["steps"]}
    assert steps["generate"]["calls"] == 3
    assert steps["generate"]["errors"] == 1
    assert steps["generate"]["p50_ms"] == 400.0
    assert steps["generate"]["p95_ms"] == 900.0

    counts = {r["label"]: r["count"] for r in m["failures"]["counts"]}
    assert counts["ignored_context"] == 2
    assert counts["wrong_refusal"] == 1


def test_empty_inputs_do_not_crash():
    m = build_metrics({}, [])
    assert m["overview"]["traces"] == 0
    assert m["overview"]["trace_error_rate"] == 0.0
    text = "\n".join(render_text(m))
    assert "no trace spans found" in text
    html_out = render_html(m)
    assert "02 · LLM Tracing Dashboard" in html_out


def test_html_escapes_untrusted_names():
    traces = {
        "t1": [
            make_span(
                "t1",
                "s1",
                "<script>alert(1)</script>",
                attributes={"tenant_id": "<img src=x onerror=alert(1)>"},
            )
        ]
    }
    html_out = render_html(build_metrics(traces, []))
    assert "<script>alert(1)</script>" not in html_out
    assert "<img src=x onerror=alert(1)>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out


def test_load_trace_files_merges_and_deduplicates(tmp_path):
    s1 = make_span("t1", "a", "answer")
    s2 = make_span("t2", "b", "answer")
    f1 = tmp_path / "one.jsonl"
    f2 = tmp_path / "two.jsonl"
    f1.write_text(json.dumps(s1) + "\n", encoding="utf-8")
    f2.write_text(json.dumps(s1) + "\n" + json.dumps(s2) + "\n", encoding="utf-8")
    merged = load_trace_files([f1, f2])
    assert set(merged) == {"t1", "t2"}
    assert len(merged["t1"]) == 1


def test_normalize_langfuse_observation_maps_fields():
    obs = {
        "id": "obs-1",
        "traceId": "tr-1",
        "parentObservationId": "obs-0",
        "name": "generate",
        "startTime": "2026-12-29T01:41:49.454Z",
        "endTime": "2026-12-29T01:41:50.454Z",
        "level": "ERROR",
        "statusMessage": "TimeoutError",
        "model": "llama3.2:3b",
        "usageDetails": {"input": 250, "output": 30},
        "costDetails": {"total": 0.0},
        "metadata": {"tenant_id": "nyumba-homes", "cost_usd_hosted": "0.0012"},
    }
    span = normalize_langfuse_observation(obs)
    assert span["trace_id"] == "tr-1"
    assert span["parent_id"] == "obs-0"
    assert span["duration_ms"] == 1000.0
    assert span["status"] == "error"
    assert span["error"] == "TimeoutError"
    assert span["attributes"]["tenant_id"] == "nyumba-homes"
    assert span["attributes"]["tokens_in"] == 250
    assert span["attributes"]["tokens_out"] == 30
    assert span["attributes"]["cost_usd_hosted"] == 0.0012
