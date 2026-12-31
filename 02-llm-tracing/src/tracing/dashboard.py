"""M6 · Observability dashboard: cost per tenant per day, step latencies, error rate & failures.

    uv run dashboard                                    # terminal summary from TRACE_FILE + M4
    uv run dashboard --file ../01-hybrid-rag/traces/traces.jsonl
    uv run dashboard --file traces/traces.jsonl --file ../01-hybrid-rag/traces/traces.jsonl
    uv run dashboard --langfuse                         # pull observations from Langfuse v4 API
    uv run dashboard --html traces/dashboard.html       # also write a self-contained HTML report
    uv run dashboard --json                             # machine-readable metrics JSON

Reads local JSONL trace files (or Langfuse's `/api/public/v2/observations` API) alongside M4's
hand-labelled failures (`data/failures.jsonl`) and produces:
- Cost & token usage per tenant per day (local $0 + hosted reference price)
- p50 / p95 / max latency and error rate per pipeline step
- Request-level error rate overall and per tenant/day
- Failure category breakdown (overall and by tenant)
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from tracing.taxonomy import CANDIDATES_FILE, FAILURES_FILE, LABELS, bar
from tracing.tracer import trace_file
from tracing.view import load, percentile

PROJECT_DIR = Path(__file__).resolve().parents[2]


def _day_from_iso(ts: str) -> str:
    if not ts:
        return "unknown"
    return ts[:10] if len(ts) >= 10 else ts


def _trace_tenant(spans: list[dict]) -> str:
    for s in spans:
        attrs = s.get("attributes") or {}
        if attrs.get("tenant_id"):
            return str(attrs["tenant_id"])
    return "-"


def _trace_day(spans: list[dict]) -> str:
    roots = [s for s in spans if s.get("parent_id") is None and s.get("start")]
    pick = roots[0] if roots else (spans[0] if spans else {})
    return _day_from_iso(str(pick.get("start") or ""))


def _parse_iso_ms(start: str | None, end: str | None) -> float:
    if not (start and end):
        return 0.0
    try:
        t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end.replace("Z", "+00:00"))
        return max(0.0, (t1 - t0).total_seconds() * 1000.0)
    except ValueError:
        return 0.0


def normalize_langfuse_observation(obs: dict[str, Any]) -> dict[str, Any]:
    """Convert one Langfuse v4 `/api/public/v2/observations` row into our JSONL span dict."""
    metadata = obs.get("metadata") or {}
    attrs: dict[str, Any] = {}
    if isinstance(metadata, dict):
        if metadata.get("tenant_id"):
            attrs["tenant_id"] = str(metadata["tenant_id"])
        if metadata.get("cost_usd_hosted") is not None:
            try:
                attrs["cost_usd_hosted"] = float(metadata["cost_usd_hosted"])
            except (TypeError, ValueError):
                pass
    if obs.get("model"):
        attrs["model"] = str(obs["model"])

    usage = obs.get("usageDetails") or obs.get("usage") or {}
    if isinstance(usage, dict):
        t_in = usage.get("input") or usage.get("promptTokens") or 0
        t_out = usage.get("output") or usage.get("completionTokens") or 0
        if t_in:
            attrs["tokens_in"] = int(t_in)
        if t_out:
            attrs["tokens_out"] = int(t_out)

    cost_details = obs.get("costDetails") or {}
    if isinstance(cost_details, dict) and cost_details.get("total") is not None:
        attrs["cost_usd"] = float(cost_details["total"])
    elif obs.get("calculatedTotalCost") is not None:
        attrs["cost_usd"] = float(obs["calculatedTotalCost"])

    duration_ms = obs.get("latency")
    if duration_ms is not None:
        duration_ms = float(duration_ms) * 1000.0
    else:
        duration_ms = _parse_iso_ms(obs.get("startTime"), obs.get("endTime"))

    is_error = str(obs.get("level") or "").upper() == "ERROR"
    return {
        "name": obs.get("name") or "unknown",
        "trace_id": obs.get("traceId") or "",
        "span_id": obs.get("id") or "",
        "parent_id": obs.get("parentObservationId"),
        "start": obs.get("startTime") or "",
        "duration_ms": round(duration_ms, 3),
        "status": "error" if is_error else "ok",
        "error": obs.get("statusMessage") if is_error else None,
        "inputs": {},
        "output": None,
        "attributes": attrs,
    }


def load_langfuse_traces(*, limit: int = 100, max_pages: int = 10) -> dict[str, list[dict]]:
    """Fetch observations from Langfuse v4 `/api/public/v2/observations` and group by trace_id."""
    load_dotenv(PROJECT_DIR / ".env", override=False)
    load_dotenv(PROJECT_DIR.parent / ".env", override=False)
    host = os.environ.get("LANGFUSE_HOST", "").rstrip("/")
    pub = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    sec = os.environ.get("LANGFUSE_SECRET_KEY", "")
    if not (host and pub and sec):
        raise RuntimeError(
            "LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set in .env"
        )
    auth = base64.b64encode(f"{pub}:{sec}".encode()).decode()
    headers = {"Authorization": f"Basic {auth}", "Accept": "application/json"}

    traces: dict[str, list[dict]] = defaultdict(list)
    cursor: str | None = None
    for _ in range(max_pages):
        params: dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        url = f"{host}/api/public/v2/observations?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not read observations from {url}: {exc}") from exc

        for obs in payload.get("data", []):
            span = normalize_langfuse_observation(obs)
            if span["trace_id"]:
                traces[span["trace_id"]].append(span)

        cursor = (payload.get("meta") or {}).get("nextCursor")
        if not cursor:
            break
    return dict(traces)


def load_trace_files(paths: list[Path]) -> dict[str, list[dict]]:
    """Merge one or more JSONL trace files, deduplicating identical (trace_id, span_id) pairs."""
    merged: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for path in paths:
        for tid, spans in load(path).items():
            for s in spans:
                key = (tid, str(s.get("span_id", "")))
                if key[1] and key in seen:
                    continue
                seen.add(key)
                merged[tid].append(s)
    return dict(merged)


def load_failures(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def build_metrics(
    traces: dict[str, list[dict]],
    failures: list[dict] | None = None,
    *,
    total_evaluated: int | None = None,
) -> dict[str, Any]:
    """Aggregate traces and labelled failures into dashboard tables."""
    failures = failures or []
    daily: dict[tuple[str, str], dict[str, Any]] = {}
    tenant_totals: dict[str, dict[str, Any]] = {}
    step_durations: dict[str, list[float]] = defaultdict(list)
    step_errors: Counter[str] = Counter()

    total_spans = 0
    error_spans = 0
    error_traces = 0
    total_in = 0
    total_out = 0
    total_cost = 0.0
    total_hosted = 0.0
    days: set[str] = set()

    for spans in traces.values():
        if not spans:
            continue
        day = _trace_day(spans)
        tenant = _trace_tenant(spans)
        days.add(day)

        trace_has_error = any(s.get("status") == "error" for s in spans)
        if trace_has_error:
            error_traces += 1

        trace_in = 0
        trace_out = 0
        trace_cost = 0.0
        trace_hosted = 0.0

        for s in spans:
            total_spans += 1
            name = str(s.get("name") or "unknown")
            dur = float(s.get("duration_ms") or 0.0)
            step_durations[name].append(dur)
            if s.get("status") == "error":
                error_spans += 1
                step_errors[name] += 1
            attrs = s.get("attributes") or {}
            trace_in += int(attrs.get("tokens_in") or 0)
            trace_out += int(attrs.get("tokens_out") or 0)
            trace_cost += float(attrs.get("cost_usd") or 0.0)
            trace_hosted += float(attrs.get("cost_usd_hosted") or 0.0)

        total_in += trace_in
        total_out += trace_out
        total_cost += trace_cost
        total_hosted += trace_hosted

        row = daily.setdefault(
            (day, tenant),
            {
                "day": day,
                "tenant": tenant,
                "requests": 0,
                "errors": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
                "cost_usd_hosted": 0.0,
            },
        )
        row["requests"] += 1
        row["errors"] += int(trace_has_error)
        row["tokens_in"] += trace_in
        row["tokens_out"] += trace_out
        row["cost_usd"] += trace_cost
        row["cost_usd_hosted"] += trace_hosted

        trow = tenant_totals.setdefault(
            tenant,
            {
                "tenant": tenant,
                "requests": 0,
                "errors": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
                "cost_usd_hosted": 0.0,
            },
        )
        trow["requests"] += 1
        trow["errors"] += int(trace_has_error)
        trow["tokens_in"] += trace_in
        trow["tokens_out"] += trace_out
        trow["cost_usd"] += trace_cost
        trow["cost_usd_hosted"] += trace_hosted

    daily_rows = []
    for key in sorted(daily):
        r = daily[key]
        r["error_rate"] = r["errors"] / r["requests"] if r["requests"] else 0.0
        r["cost_usd"] = round(r["cost_usd"], 6)
        r["cost_usd_hosted"] = round(r["cost_usd_hosted"], 6)
        daily_rows.append(r)

    tenant_rows = []
    for tenant in sorted(tenant_totals):
        r = tenant_totals[tenant]
        r["error_rate"] = r["errors"] / r["requests"] if r["requests"] else 0.0
        r["cost_usd"] = round(r["cost_usd"], 6)
        r["cost_usd_hosted"] = round(r["cost_usd_hosted"], 6)
        tenant_rows.append(r)

    step_rows = []
    for name, vals in sorted(step_durations.items(), key=lambda kv: -percentile(kv[1], 50)):
        calls = len(vals)
        errs = step_errors[name]
        step_rows.append(
            {
                "step": name,
                "calls": calls,
                "errors": errs,
                "error_rate": errs / calls if calls else 0.0,
                "p50_ms": round(percentile(vals, 50), 1),
                "p95_ms": round(percentile(vals, 95), 1),
                "max_ms": round(max(vals), 1),
            }
        )

    failure_counts = Counter(f["label"] for f in failures if "label" in f)
    failure_rows = [
        {"label": label, "count": failure_counts[label]}
        for label in sorted(
            set(LABELS) | set(failure_counts),
            key=lambda lbl: (-failure_counts[lbl], lbl),
        )
        if failure_counts[label] > 0 or label in LABELS
    ]
    failures_by_tenant: dict[str, dict[str, int]] = {}
    for f in failures:
        t = str(f.get("tenant") or "-")
        lbl = str(f.get("label") or "unknown")
        failures_by_tenant.setdefault(t, {})
        failures_by_tenant[t][lbl] = failures_by_tenant[t].get(lbl, 0) + 1

    total_traces = len(traces)
    sorted_days = sorted(d for d in days if d != "unknown")
    return {
        "overview": {
            "traces": total_traces,
            "spans": total_spans,
            "error_traces": error_traces,
            "trace_error_rate": error_traces / total_traces if total_traces else 0.0,
            "error_spans": error_spans,
            "span_error_rate": error_spans / total_spans if total_spans else 0.0,
            "tokens_in": total_in,
            "tokens_out": total_out,
            "cost_usd": round(total_cost, 6),
            "cost_usd_hosted": round(total_hosted, 6),
            "date_start": sorted_days[0] if sorted_days else None,
            "date_end": sorted_days[-1] if sorted_days else None,
        },
        "daily_tenant_cost": daily_rows,
        "tenant_totals": tenant_rows,
        "steps": step_rows,
        "failures": {
            "total": len(failures),
            "evaluated": total_evaluated,
            "counts": failure_rows,
            "by_tenant": failures_by_tenant,
        },
    }


def render_text(m: dict[str, Any]) -> list[str]:
    ov = m["overview"]
    span_range = (
        f"{ov['date_start']} .. {ov['date_end']}"
        if ov["date_start"] and ov["date_start"] != ov["date_end"]
        else (ov["date_start"] or "no dates")
    )
    lines = [
        f"Observability Dashboard  ({span_range})",
        "=" * 74,
        (
            f"traces: {ov['traces']}  ·  spans: {ov['spans']}  ·  "
            f"trace error rate: {ov['error_traces']}/{ov['traces']} "
            f"({ov['trace_error_rate'] * 100:.1f}%)"
        ),
        (
            f"tokens: {ov['tokens_in']} in / {ov['tokens_out']} out  ·  "
            f"cost: ${ov['cost_usd']:.4f} local / ${ov['cost_usd_hosted']:.4f} if hosted"
        ),
        "",
        "Cost & error rate per tenant per day",
        "-" * 74,
    ]
    if m["daily_tenant_cost"]:
        lines.append(
            f"{'day':<12}{'tenant':<16}{'reqs':>5}{'err%':>7}"
            f"{'tok in':>9}{'tok out':>9}{'local$':>9}{'hosted$':>10}"
        )
        for r in m["daily_tenant_cost"]:
            lines.append(
                f"{r['day']:<12}{r['tenant']:<16}{r['requests']:>5}"
                f"{r['error_rate'] * 100:>6.1f}%{r['tokens_in']:>9}{r['tokens_out']:>9}"
                f"{r['cost_usd']:>9.4f}{r['cost_usd_hosted']:>10.4f}"
            )
    else:
        lines.append("  (no trace spans found)")

    lines += ["", "Latency & error rate per step", "-" * 74]
    if m["steps"]:
        lines.append(
            f"{'step':<18}{'calls':>7}{'errs':>6}{'err%':>8}"
            f"{'p50 ms':>11}{'p95 ms':>11}{'max ms':>11}"
        )
        for s in m["steps"]:
            lines.append(
                f"{s['step']:<18}{s['calls']:>7}{s['errors']:>6}"
                f"{s['error_rate'] * 100:>7.1f}%"
                f"{s['p50_ms']:>11.1f}{s['p95_ms']:>11.1f}{s['max_ms']:>11.1f}"
            )
    else:
        lines.append("  (no trace spans found)")

    f = m["failures"]
    header = f"Failure category counts ({f['total']} labelled"
    if f["evaluated"]:
        header += f" out of {f['evaluated']} evaluated"
    header += ")"
    lines += ["", header, "-" * 74]
    top = max((r["count"] for r in f["counts"]), default=1) or 1
    if f["total"]:
        for r in f["counts"]:
            lines.append(f"{r['label']:<18}{r['count']:>4}  {bar(r['count'], top)}")
    else:
        lines.append("  (no labelled failures loaded)")
    return lines


def _svg_bars(items: list[tuple[str, float, str]], *, color: str = "#2563eb") -> str:
    """Minimal self-contained horizontal SVG bar chart."""
    if not items:
        return "<p class='empty'>No data yet.</p>"
    top = max((v for _, v, _ in items), default=1.0) or 1.0
    row_h, pad_top, label_w, bar_max, val_w = 28, 8, 155, 290, 95
    width = label_w + bar_max + val_w + 16
    height = pad_top * 2 + row_h * len(items)
    parts = [
        f"<svg viewBox='0 0 {width} {height}' width='100%' role='img' class='chart'>",
    ]
    for i, (label, val, val_label) in enumerate(items):
        y = pad_top + i * row_h
        w = max(2.0, (val / top) * bar_max) if val > 0 else 0.0
        parts.append(
            f"<text x='{label_w - 10}' y='{y + 17}' text-anchor='end' class='lbl'>"
            f"{html.escape(label)}</text>"
        )
        parts.append(
            f"<rect x='{label_w}' y='{y + 4}' width='{bar_max}' height='18' rx='4' class='track'/>"
        )
        if w > 0:
            parts.append(
                f"<rect x='{label_w}' y='{y + 4}' width='{w:.1f}' height='18' rx='4' "
                f"fill='{color}'/>"
            )
        parts.append(
            f"<text x='{label_w + bar_max + 8}' y='{y + 17}' class='val'>"
            f"{html.escape(val_label)}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def render_html(m: dict[str, Any]) -> str:
    """Render a self-contained static HTML dashboard with inline SVG charts."""
    ov = m["overview"]
    date_span = (
        f"{ov['date_start']} .. {ov['date_end']}"
        if ov["date_start"] and ov["date_start"] != ov["date_end"]
        else (ov["date_start"] or "No trace dates")
    )

    daily_trs = (
        "\n".join(
            "<tr>"
            f"<td>{html.escape(r['day'])}</td>"
            f"<td><code>{html.escape(r['tenant'])}</code></td>"
            f"<td class='num'>{r['requests']}</td>"
            f"<td class='num'>{r['error_rate'] * 100:.1f}%</td>"
            f"<td class='num'>{r['tokens_in']:,}</td>"
            f"<td class='num'>{r['tokens_out']:,}</td>"
            f"<td class='num'>${r['cost_usd']:.4f}</td>"
            f"<td class='num'>${r['cost_usd_hosted']:.4f}</td>"
            "</tr>"
            for r in m["daily_tenant_cost"]
        )
        or "<tr><td colspan='8' class='empty'>No trace spans loaded.</td></tr>"
    )

    step_trs = (
        "\n".join(
            "<tr>"
            f"<td><code>{html.escape(s['step'])}</code></td>"
            f"<td class='num'>{s['calls']}</td>"
            f"<td class='num'>{s['errors']}</td>"
            f"<td class='num'>{s['error_rate'] * 100:.1f}%</td>"
            f"<td class='num'>{s['p50_ms']:.1f} ms</td>"
            f"<td class='num'>{s['p95_ms']:.1f} ms</td>"
            f"<td class='num'>{s['max_ms']:.1f} ms</td>"
            "</tr>"
            for s in m["steps"]
        )
        or "<tr><td colspan='7' class='empty'>No trace spans loaded.</td></tr>"
    )

    tenant_chart = _svg_bars(
        [
            (
                r["tenant"],
                r["cost_usd_hosted"],
                f"${r['cost_usd_hosted']:.4f} ({r['requests']} req)",
            )
            for r in m["tenant_totals"]
        ],
        color="#059669",
    )
    latency_chart = _svg_bars(
        [
            (s["step"], s["p95_ms"], f"p50 {s['p50_ms']:.0f} / p95 {s['p95_ms']:.0f} ms")
            for s in m["steps"]
        ],
        color="#2563eb",
    )
    failure_chart = _svg_bars(
        [(r["label"], float(r["count"]), str(r["count"])) for r in m["failures"]["counts"]],
        color="#d97706",
    )

    eval_note = (
        f"{m['failures']['total']} / {m['failures']['evaluated']} evaluated"
        if m["failures"]["evaluated"]
        else f"{m['failures']['total']} labelled"
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>02 · LLM Tracing Dashboard</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #64748b;
    --border: #e2e8f0; --track: #f1f5f9; --accent: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 2rem 1.5rem; font-family: system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }}
  .wrap {{ max-width: 1040px; margin: 0 auto; }}
  header {{
    display: flex; justify-content: space-between; align-items: baseline;
    flex-wrap: wrap; gap: 1rem; margin-bottom: 1.5rem;
  }}
  h1 {{ margin: 0; font-size: 1.6rem; }}
  .sub {{ color: var(--muted); font-size: 0.92rem; }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 1rem; margin-bottom: 1.5rem;
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 1.1rem 1.25rem; margin-bottom: 1.25rem;
  }}
  .kpi-label {{
    font-size: 0.78rem; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--muted);
  }}
  .kpi-val {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }}
  .kpi-sub {{ font-size: 0.82rem; color: var(--muted); margin-top: 0.15rem; }}
  h2 {{ margin: 0 0 0.85rem; font-size: 1.1rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ padding: 0.55rem 0.65rem; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{
    font-size: 0.78rem; text-transform: uppercase;
    letter-spacing: 0.03em; color: var(--muted);
  }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .empty {{ color: var(--muted); font-style: italic; }}
  .grid-2 {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 1.25rem;
  }}
  .chart .lbl {{ font-size: 12px; fill: var(--ink); font-family: ui-monospace, monospace; }}
  .chart .val {{ font-size: 12px; fill: var(--muted); font-variant-numeric: tabular-nums; }}
  .chart .track {{ fill: var(--track); }}
  code {{
    background: var(--track); padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.86em;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>02 · LLM Tracing Dashboard</h1>
      <div class="sub">
        Cost per tenant per day · p50/p95 step latency · error rate · failure taxonomy
      </div>
    </div>
    <div class="sub">{html.escape(date_span)}</div>
  </header>

  <section class="kpis">
    <div class="card">
      <div class="kpi-label">Traces / Spans</div>
      <div class="kpi-val">{ov["traces"]:,}</div>
      <div class="kpi-sub">{ov["spans"]:,} total spans</div>
    </div>
    <div class="card">
      <div class="kpi-label">Trace Error Rate</div>
      <div class="kpi-val">{ov["trace_error_rate"] * 100:.1f}%</div>
      <div class="kpi-sub">{ov["error_traces"]} errored trace(s)</div>
    </div>
    <div class="card">
      <div class="kpi-label">Hosted Ref. Cost</div>
      <div class="kpi-val">${ov["cost_usd_hosted"]:.4f}</div>
      <div class="kpi-sub">
        ${ov["cost_usd"]:.4f} local · {ov["tokens_in"]:,} in / {ov["tokens_out"]:,} out
      </div>
    </div>
    <div class="card">
      <div class="kpi-label">Labelled Failures</div>
      <div class="kpi-val">{m["failures"]["total"]}</div>
      <div class="kpi-sub">{html.escape(eval_note)}</div>
    </div>
  </section>

  <div class="card">
    <h2>Cost &amp; Error Rate per Tenant per Day</h2>
    <table>
      <thead>
        <tr>
          <th>Day</th><th>Tenant</th><th class="num">Reqs</th><th class="num">Err %</th>
          <th class="num">Tokens In</th><th class="num">Tokens Out</th>
          <th class="num">Local $</th><th class="num">Hosted Ref $</th>
        </tr>
      </thead>
      <tbody>{daily_trs}</tbody>
    </table>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Hosted Reference Cost by Tenant</h2>
      {tenant_chart}
    </div>
    <div class="card">
      <h2>Failure Category Counts ({html.escape(eval_note)})</h2>
      {failure_chart}
    </div>
  </div>

  <div class="card">
    <h2>Latency (p50 / p95) &amp; Error Rate per Step</h2>
    {latency_chart}
    <table style="margin-top: 1rem;">
      <thead>
        <tr>
          <th>Step</th><th class="num">Calls</th><th class="num">Errors</th>
          <th class="num">Err %</th><th class="num">p50</th>
          <th class="num">p95</th><th class="num">Max</th>
        </tr>
      </thead>
      <tbody>{step_trs}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Dashboard of cost/tenant/day, p50/p95 latency, error rate and failures."
    )
    parser.add_argument(
        "--file",
        action="append",
        type=Path,
        default=None,
        help="JSONL trace file (repeatable; defaults to TRACE_FILE)",
    )
    parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Read observations from self-hosted Langfuse (/api/public/v2/observations)",
    )
    parser.add_argument(
        "--failures",
        type=Path,
        default=FAILURES_FILE,
        help=f"Hand-labelled failures JSONL (default {FAILURES_FILE})",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=CANDIDATES_FILE,
        help=f"Eval candidates JSONL for total count (default {CANDIDATES_FILE})",
    )
    parser.add_argument("--html", type=Path, default=None, help="Write static HTML dashboard here")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print metrics as JSON")
    args = parser.parse_args(argv)

    if args.langfuse:
        try:
            traces = load_langfuse_traces()
        except RuntimeError as exc:
            sys.exit(str(exc))
    else:
        files = args.file or [trace_file()]
        traces = load_trace_files(files)

    failures = load_failures(args.failures)
    total_eval = None
    if args.candidates.exists():
        total_eval = sum(1 for ln in args.candidates.read_text("utf-8").splitlines() if ln.strip())

    metrics = build_metrics(traces, failures, total_evaluated=total_eval)

    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_html(metrics), encoding="utf-8")

    if args.as_json:
        print(json.dumps(metrics, indent=2))
    else:
        print("\n".join(render_text(metrics)))
        if args.html:
            print(f"\nHTML dashboard written to {args.html}")
