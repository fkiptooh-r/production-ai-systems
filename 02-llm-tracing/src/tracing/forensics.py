"""M5 · Forensics tool: diagnose why a traced RAG answer went wrong.

    uv run forensics <trace_id>                              # rules-only on a trace or M4 run
    uv run forensics <trace_id> --file ../01-hybrid-rag/traces/traces.jsonl
    uv run forensics <trace_id> --llm                        # add Ollama claim-vs-context check
    uv run forensics --eval                                  # score rules-only on all 96 M4 runs
    uv run forensics --eval --llm                            # score rules + LLM on all 96 M4 runs

Two stages, in pipeline order (first broken stage gets the blame):
1. Deterministic trace checks: span errors/timeouts, empty citation-only replies, gold chunk
   retrieval and rerank survival, wrong refusals, and citation contract checks. Fast, zero LLM.
2. Optional LLM classifier (--llm): reads the question, retrieved chunk texts, and answer to
   catch failures trace metadata cannot see — wrong arithmetic, ignored conditions, and invented
   facts that still cite a real chunk.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from tracing.taxonomy import CANDIDATES_FILE, FAILURES_FILE, LABELS, RUNS_DIR, first_stage
from tracing.tracer import trace_file
from tracing.view import load, render

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_DIR = PROJECT_DIR.parent / "01-hybrid-rag" / "data" / "tenants"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2:3b"

CITATION_RE = re.compile(r"\[(\d+)\]")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

ANSWER_VERDICTS = ("ok", "ignored_context", "hallucination")
REFUSAL_VERDICTS = ("ok", "wrong_refusal")

ANSWER_SYSTEM = """You audit a letting-agency chatbot's answer against its retrieved sources.

Compare the answer carefully against ONLY the numbered sources:
- Check numbers, dates, grace periods, calculations, negations, and unit-type conditions.
- Check if the answer invents a rule, fee, or formula not stated in any source.

First write a short one-sentence reason (max 25 words) comparing the source rule to the answer,
then pick exactly one verdict:
- "ok": factually supported by the sources and answers the question correctly.
- "ignored_context": the relevant rule is in the sources, but the answer misreads a condition,
  flips yes/no, skips a grace period, or gets the arithmetic wrong.
- "hallucination": invents a fact, fee, or formula not stated in any source."""

REFUSAL_SYSTEM = """You audit a letting-agency chatbot that replied "I don't know".

Read ONLY the numbered sources. First write a short one-sentence reason (max 25 words), then pick:
- "wrong_refusal": the sources actually answer the question OR contradict a false premise in it.
- "ok": none of the sources cover the question, so "I don't know" is right."""


def _classifier_schema(verdicts: tuple[str, ...]) -> dict:
    # Reason comes BEFORE verdict so the model compares source vs answer before deciding.
    return {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "One short sentence comparing the source rule against the answer.",
            },
            "verdict": {"type": "string", "enum": list(verdicts)},
        },
        "required": ["reason", "verdict"],
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class TraceCase:
    """Normalised view of one answered request, from a trace file and/or an eval run."""

    trace_id: str
    tenant_id: str | None = None
    question: str = ""
    answer: str = ""
    model: str | None = None
    retrieved: list[str] = field(default_factory=list)
    first_stage_pool: list[str] | None = None
    cited: list[str] = field(default_factory=list)
    abstained: bool = False
    error: tuple[str, str] | None = None  # (deepest failing span name, error text)
    gold: list[str] | None = None
    answerable: bool | None = None
    spans: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Diagnosis:
    trace_id: str
    cause: str  # one of LABELS or "ok"
    confidence: str  # "high" | "medium" | "low"
    reason: str
    checks: list[tuple[str, str]]
    method: str  # "rules" | "llm"


LLMClassifier = Callable[[str, str, list[tuple[str, str]], bool], tuple[str, str]]


def _is_abstention(text: str) -> bool:
    return "don't know" in text.lower().replace("’", "'")


def _strip_citations(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", " ", CITATION_RE.sub("", text)).strip()


def _out_of_range_citations(answer: str, retrieved_count: int) -> list[int]:
    if not retrieved_count:
        return []
    return [
        int(m.group(1))
        for m in CITATION_RE.finditer(answer)
        if not (1 <= int(m.group(1)) <= retrieved_count)
    ]


def deepest_error(spans: list[dict]) -> tuple[str, str] | None:
    """Return (span_name, error) for the deepest span with status=='error'."""
    by_id = {s["span_id"]: s for s in spans if "span_id" in s}

    def depth(s: dict) -> int:
        d, cur, seen = 0, s.get("parent_id"), set()
        while cur and cur in by_id and cur not in seen:
            seen.add(cur)
            d += 1
            cur = by_id[cur].get("parent_id")
        return d

    errored = [s for s in spans if s.get("status") == "error"]
    if not errored:
        return None
    leaf = max(errored, key=depth)
    return leaf.get("name", "unknown"), leaf.get("error") or "unknown error"


def extract_case(
    trace_id: str,
    spans: list[dict],
    record: dict | None = None,
    gold_override: list[str] | None = None,
) -> TraceCase:
    """Combine spans from a JSONL trace with an optional eval run record."""
    ans_span = next((s for s in spans if s.get("name") == "answer"), None)
    gen_span = next((s for s in spans if s.get("name") == "generate"), None)
    attrs = ans_span.get("attributes", {}) if ans_span else {}
    inputs = ans_span.get("inputs", {}) if ans_span else {}

    tenant_id = (record or {}).get("tenant") or attrs.get("tenant_id")
    if tenant_id is None:
        tenant_id = next(
            (
                s.get("attributes", {}).get("tenant_id")
                for s in spans
                if "tenant_id" in s.get("attributes", {})
            ),
            None,
        )

    question = (record or {}).get("question") or inputs.get("question", "")
    answer_text = (record or {}).get("answer")
    if answer_text is None:
        answer_text = (ans_span or {}).get("output") or (gen_span or {}).get("output") or ""

    model = attrs.get("model") or (gen_span or {}).get("attributes", {}).get("model")

    retrieved = list((record or {}).get("retrieved") or attrs.get("retrieved") or [])
    if not retrieved:
        search = next(
            (
                s
                for s in spans
                if s.get("name")
                in ("rerank_search", "hybrid_search", "vector_search", "keyword_search")
                and isinstance(s.get("output"), list)
            ),
            None,
        )
        if search:
            retrieved = list(search["output"])

    cited = list(
        (record or {}).get("cited") if record and "cited" in record else attrs.get("cited") or []
    )
    if "abstained" in (record or {}):
        abstained = bool(record["abstained"])  # type: ignore[index]
    elif "abstained" in attrs:
        abstained = bool(attrs["abstained"])
    else:
        abstained = _is_abstention(answer_text)

    pool = first_stage(spans) if spans else None
    err = deepest_error(spans) if spans else None

    if record and "evidence" in record:
        ev = record["evidence"]
        gold: list[str] | None = list(ev.get("gold", []))
        answerable: bool | None = bool(ev.get("answerable"))
        if err is None and ev.get("error"):
            err = ("trace", ev["error"])
        if pool is None and ev.get("gold_in_first_stage") is True and gold:
            pool = list(gold)
    elif record and "gold" in record:
        gold = list(record["gold"])
        answerable = record.get("expected") is not None
    else:
        gold = None
        answerable = None

    if gold_override is not None:
        gold = list(gold_override)
        answerable = len(gold) > 0

    return TraceCase(
        trace_id=trace_id,
        tenant_id=tenant_id,
        question=question,
        answer=answer_text,
        model=model,
        retrieved=retrieved,
        first_stage_pool=pool,
        cited=cited,
        abstained=abstained,
        error=err,
        gold=gold,
        answerable=answerable,
        spans=spans,
    )


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    trail: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        text = " ".join("\n".join(buf).split())
        if text:
            sections.append((" > ".join(t for _, t in trail), text))
        buf.clear()

    for line in markdown.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            while trail and trail[-1][0] >= level:
                trail.pop()
            trail.append((level, m.group(2)))
        else:
            buf.append(line)
    flush()
    return sections


def load_chunks(
    docs_dir: Path = DEFAULT_DOCS_DIR, size: int = 120, overlap: int = 20
) -> dict[str, str]:
    """Rebuild heading-chunk text map {chunk_id: full_text} matching lab 01's default ingest."""
    chunks: dict[str, str] = {}
    if not docs_dir.exists():
        return chunks
    step = size - overlap
    for tenant_dir in sorted(p for p in docs_dir.iterdir() if p.is_dir()):
        tenant_id = tenant_dir.name
        for md_file in sorted(tenant_dir.glob("*.md")):
            idx = 0
            for path, text in _split_sections(md_file.read_text("utf-8")):
                words = text.split()
                if len(words) <= size:
                    windows = [" ".join(words)] if words else []
                else:
                    windows = []
                    for start in range(0, len(words), step):
                        windows.append(" ".join(words[start : start + size]))
                        if start + size >= len(words):
                            break
                for w in windows:
                    cid = f"{tenant_id}/{md_file.name}#{idx}"
                    chunks[cid] = f"{path}\n{w}" if path else w
                    idx += 1
    return chunks


def ollama_classify(
    question: str,
    answer: str,
    sources: list[tuple[str, str]],
    abstained: bool,
    *,
    model: str = DEFAULT_MODEL,
    base_url: str | None = None,
    timeout: float = 60.0,
) -> tuple[str, str]:
    """Ask local Ollama to verify whether the answer is supported by the retrieved chunks."""
    load_dotenv(PROJECT_DIR.parent / ".env", override=False)
    url = (base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL).rstrip("/") + "/api/chat"
    verdicts = REFUSAL_VERDICTS if abstained else ANSWER_VERDICTS
    system_prompt = REFUSAL_SYSTEM if abstained else ANSWER_SYSTEM
    numbered = "\n\n".join(f"[{i}] ({cid})\n{text}" for i, (cid, text) in enumerate(sources, 1))
    user_msg = (
        f"Sources:\n{numbered}\n\n"
        f"Question: {question}\n"
        f"Chatbot answer: {answer}\n\n"
        "Compare the chatbot answer against ONLY the sources above."
    )
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "format": _classifier_schema(verdicts),
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not reach Ollama at {url}: {exc}") from exc

    parsed = json.loads(data["message"]["content"])
    verdict = parsed.get("verdict", "ok")
    if verdict not in verdicts:
        verdict = "ok"
    return verdict, str(parsed.get("reason", "")).strip()


def diagnose(
    case: TraceCase,
    *,
    chunks: dict[str, str] | None = None,
    classifier: LLMClassifier | None = None,
) -> Diagnosis:
    """Run ordered pipeline checks and (optionally) an LLM content check on one TraceCase."""
    checks: list[tuple[str, str]] = []

    # 1. Span errors / timeouts
    if case.error:
        span_name, msg = case.error
        checks.append(("span error", f"{span_name}: {msg}"))
        return Diagnosis(
            trace_id=case.trace_id,
            cause="timeout",
            confidence="high",
            reason=f"Span '{span_name}' failed: {msg}",
            checks=checks,
            method="rules",
        )
    checks.append(("span error", "none"))

    # 2. Retrieval & rerank checks (when gold chunks are known)
    gold_set = set(case.gold or [])
    retrieved_set = set(case.retrieved)
    if case.gold is not None:
        if not case.answerable:
            checks.append(("gold", "unanswerable (not in corpus)"))
        else:
            in_retrieved = bool(gold_set & retrieved_set)
            if case.first_stage_pool is not None:
                in_pool = bool(gold_set & set(case.first_stage_pool))
                checks.append(("first stage", "gold found" if in_pool else "gold missing"))
            else:
                in_pool = False
            status = "gold present" if in_retrieved else "gold missing"
            checks.append(("retrieved", f"{len(case.retrieved)} chunks ({status})"))
            if not in_retrieved:
                if in_pool:
                    return Diagnosis(
                        trace_id=case.trace_id,
                        cause="rerank_drop",
                        confidence="high",
                        reason="Gold chunk was retrieved in stage 1, then dropped by the reranker.",
                        checks=checks,
                        method="rules",
                    )
                return Diagnosis(
                    trace_id=case.trace_id,
                    cause="retrieval_miss",
                    confidence="high",
                    reason=f"Gold chunk ({', '.join(case.gold)}) was never retrieved.",
                    checks=checks,
                    method="rules",
                )
    else:
        checks.append(("retrieved", f"{len(case.retrieved)} chunks (no gold labels supplied)"))

    # 3. Unanswerable question handling
    if case.answerable is False:
        if case.abstained:
            checks.append(("refusal", "correctly abstained"))
            return Diagnosis(
                trace_id=case.trace_id,
                cause="ok",
                confidence="high",
                reason="Correctly said 'I don't know' on an unanswerable question.",
                checks=checks,
                method="rules",
            )
        checks.append(("refusal", "answered an unanswerable question"))
        return Diagnosis(
            trace_id=case.trace_id,
            cause="hallucination",
            confidence="high",
            reason="Question is not in the tenant's documents, yet the model did not abstain.",
            checks=checks,
            method="rules",
        )

    # 4. Wrong refusal on answerable questions (or live abstention check via LLM)
    if case.abstained:
        if case.answerable is True:
            checks.append(("refusal", "abstained despite gold chunk being retrieved"))
            return Diagnosis(
                trace_id=case.trace_id,
                cause="wrong_refusal",
                confidence="high",
                reason="Model replied 'I don't know' even though the gold chunk was retrieved.",
                checks=checks,
                method="rules",
            )
        if classifier and chunks:
            sources = [(cid, chunks[cid]) for cid in case.retrieved if cid in chunks]
            if sources:
                verdict, reason = classifier(case.question, case.answer, sources, True)
                checks.append(("content (llm)", f"{verdict}: {reason}"))
                if verdict == "wrong_refusal":
                    return Diagnosis(
                        case.trace_id, "wrong_refusal", "medium", reason, checks, "llm"
                    )
                return Diagnosis(case.trace_id, "ok", "medium", reason, checks, "llm")
        checks.append(("refusal", "abstained (pass --gold or --llm to verify)"))
        return Diagnosis(
            trace_id=case.trace_id,
            cause="ok",
            confidence="low",
            reason="Model abstained; pass --gold or --llm to verify if sources had the answer.",
            checks=checks,
            method="rules",
        )

    # 5. Empty / citation-only reply (e.g. "[1]")
    if not _strip_citations(case.answer):
        checks.append(("format", "answer contains no text outside citation markers"))
        return Diagnosis(
            trace_id=case.trace_id,
            cause="format_error",
            confidence="high",
            reason="Answer has citation markers (or whitespace) with no actual text.",
            checks=checks,
            method="rules",
        )

    # 6. Citation checks
    bad_nums = _out_of_range_citations(case.answer, len(case.retrieved))
    if bad_nums:
        checks.append(("citations", f"out-of-range markers: {bad_nums}"))
    elif case.cited:
        gold_cited = bool(gold_set & set(case.cited)) if gold_set else None
        suffix = (
            "" if gold_cited is None else (" (includes gold)" if gold_cited else " (misses gold)")
        )
        checks.append(("citations", f"{len(case.cited)} cited{suffix}"))
    else:
        checks.append(("citations", "none (missing required [n] citation)"))

    # 7. Optional LLM content check runs BEFORE blaming missing citations so that an uncited
    #    *wrong* answer is diagnosed as ignored_context/hallucination rather than format_error.
    if classifier and chunks:
        sources = [(cid, chunks[cid]) for cid in case.retrieved if cid in chunks]
        if sources:
            verdict, reason = classifier(case.question, case.answer, sources, False)
            checks.append(("content (llm)", f"{verdict}: {reason}"))
            if verdict in ("ignored_context", "hallucination"):
                return Diagnosis(case.trace_id, verdict, "medium", reason, checks, "llm")
            if bad_nums:
                return Diagnosis(
                    case.trace_id,
                    "format_error",
                    "high",
                    f"Answer cited out-of-range source(s) {bad_nums}.",
                    checks,
                    "rules",
                )
            if not case.cited:
                return Diagnosis(
                    case.trace_id,
                    "format_error",
                    "high",
                    "Answer looks factually supported, but omitted required [n] citations.",
                    checks,
                    "rules",
                )
            if gold_set and not (gold_set & set(case.cited)):
                return Diagnosis(
                    case.trace_id,
                    "ignored_context",
                    "medium",
                    "Gold chunk was retrieved, but the answer cited a different chunk.",
                    checks,
                    "rules",
                )
            return Diagnosis(case.trace_id, "ok", "medium", reason, checks, "llm")

    # Deterministic fallback when --llm is off
    if bad_nums:
        return Diagnosis(
            case.trace_id,
            "format_error",
            "high",
            f"Answer cited out-of-range source(s) {bad_nums}.",
            checks,
            "rules",
        )
    if not case.cited:
        return Diagnosis(
            case.trace_id,
            "format_error",
            "high",
            "Answer omitted required [n] citation markers.",
            checks,
            "rules",
        )
    if gold_set and not (gold_set & set(case.cited)):
        return Diagnosis(
            case.trace_id,
            "ignored_context",
            "medium",
            "Gold chunk was retrieved, but the answer cited a different chunk.",
            checks,
            "rules",
        )

    checks.append(("content", "not checked (pass --llm to verify claims against sources)"))
    return Diagnosis(
        trace_id=case.trace_id,
        cause="ok",
        confidence="low",
        reason="All trace and citation checks passed; pass --llm to verify claim faithfulness.",
        checks=checks,
        method="rules",
    )


def format_report(case: TraceCase, diag: Diagnosis) -> list[str]:
    lines = [
        f"trace    {case.trace_id}",
        f"tenant   {case.tenant_id or '-'}  ·  model {case.model or '-'}",
    ]
    if case.question:
        lines.append(f"question {case.question}")
    if case.answer:
        preview = " ".join(case.answer.split())
        lines.append(f"answer   {preview[:160]}{'...' if len(preview) > 160 else ''}")
    lines += [
        "",
        f"cause    {diag.cause}  (confidence: {diag.confidence}, via {diag.method})",
        f"reason   {diag.reason}",
        "",
        "evidence:",
    ]
    for name, value in diag.checks:
        lines.append(f"  - {name:<14} {value}")
    if case.spans:
        lines += ["", "spans:"]
        lines.extend("  " + line for line in render(case.spans))
    return lines


def load_eval_records(
    runs_dir: Path = RUNS_DIR, candidates_file: Path = CANDIDATES_FILE
) -> dict[str, dict]:
    """Load run records keyed by trace_id (merging candidates.jsonl evidence when present)."""
    by_trace: dict[str, dict] = {}
    if runs_dir.exists():
        for run_file in sorted(runs_dir.glob("*.jsonl")):
            for line in run_file.read_text("utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rec["run"] = run_file.stem
                    by_trace[rec["trace_id"]] = rec
    if candidates_file.exists():
        for line in candidates_file.read_text("utf-8").splitlines():
            if line.strip():
                cand = json.loads(line)
                tid = cand["trace_id"]
                if tid in by_trace:
                    by_trace[tid]["evidence"] = cand["evidence"]
                else:
                    by_trace[tid] = cand
    return by_trace


def evaluate_forensics(
    records: list[dict],
    failures: dict[str, str],
    *,
    chunks: dict[str, str] | None = None,
    classifier: LLMClassifier | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Score diagnose() against M4 hand labels (truth = failure label or 'ok')."""
    total = len(records)
    exact_all = 0
    exact_fail = 0
    tp = fp = fn = tn = 0
    per_truth: dict[str, Counter] = {}
    misses: list[dict] = []

    for i, rec in enumerate(records, 1):
        tid = rec["trace_id"]
        truth = failures.get(tid, "ok")
        case = extract_case(tid, [], record=rec)
        diag = diagnose(case, chunks=chunks, classifier=classifier)
        pred = diag.cause

        per_truth.setdefault(truth, Counter())[pred] += 1
        if pred == truth:
            exact_all += 1
            if truth != "ok":
                exact_fail += 1
        else:
            misses.append(
                {
                    "id": rec.get("id"),
                    "run": rec.get("run"),
                    "trace_id": tid,
                    "truth": truth,
                    "pred": pred,
                    "reason": diag.reason,
                }
            )

        truth_bad, pred_bad = truth != "ok", pred != "ok"
        if truth_bad and pred_bad:
            tp += 1
        elif not truth_bad and pred_bad:
            fp += 1
        elif truth_bad and not pred_bad:
            fn += 1
        else:
            tn += 1

        if on_progress:
            on_progress(i, total)

    fail_total = tp + fn
    pass_total = tn + fp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / fail_total if fail_total else 0.0
    return {
        "total": total,
        "fail_total": fail_total,
        "pass_total": pass_total,
        "exact_all": exact_all,
        "exact_fail": exact_fail,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fail_precision": precision,
        "fail_recall": recall,
        "per_truth": {k: dict(v) for k, v in per_truth.items()},
        "misses": misses,
    }


def format_eval(res: dict) -> list[str]:
    tot, fail_tot = res["total"], res["fail_total"]
    all_pct = res["exact_all"] / tot * 100 if tot else 0.0
    fail_pct = res["exact_fail"] / fail_tot * 100 if fail_tot else 0.0
    flagged = res["tp"] + res["fp"]
    rec_pct = res["fail_recall"] * 100
    prec_pct = res["fail_precision"] * 100
    lines = [
        f"Evaluated {tot} answers ({fail_tot} bad, {res['pass_total']} good)",
        f"  exact label match (all)     {res['exact_all']:>2} / {tot} ({all_pct:.0f}%)",
        f"  exact label match (bad)     {res['exact_fail']:>2} / {fail_tot} ({fail_pct:.0f}%)",
        f"  bad-answer recall           {res['tp']:>2} / {fail_tot} ({rec_pct:.0f}%)",
        f"  bad-answer precision        {res['tp']:>2} / {flagged} ({prec_pct:.0f}%)",
        f"  false alarms on good        {res['fp']:>2} / {res['pass_total']}",
        "",
        "by ground-truth label:",
    ]
    for label in ("ok", *LABELS):
        preds = res["per_truth"].get(label)
        if not preds:
            continue
        tot = sum(preds.values())
        hits = preds.get(label, 0)
        detail = ", ".join(f"{k} {v}" for k, v in sorted(preds.items(), key=lambda kv: -kv[1]))
        lines.append(f"  {label:<16} {hits:>2}/{tot:<2}  ->  {detail}")
    return lines


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Diagnose likely failure cause from a trace id.")
    parser.add_argument("trace_id", nargs="?", help="trace id or unique prefix")
    parser.add_argument("--file", type=Path, default=None, help="JSONL trace file")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="M4 eval runs dir")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR, help="tenant docs dir")
    parser.add_argument("--gold", action="append", default=None, help="gold chunk id (repeatable)")
    parser.add_argument("--llm", action="store_true", help="verify claims via Ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model ({DEFAULT_MODEL})")
    parser.add_argument("--eval", action="store_true", help="benchmark on all 96 M4 answers")
    parser.add_argument("--limit", type=int, default=None, help="limit --eval to first N answers")
    args = parser.parse_args(argv)

    chunks = load_chunks(args.docs) if args.llm else None
    classifier: LLMClassifier | None = None
    if args.llm:

        def _classify(q: str, a: str, src: list[tuple[str, str]], abst: bool) -> tuple[str, str]:
            return ollama_classify(q, a, src, abst, model=args.model)

        classifier = _classify

    if args.eval:
        by_trace = load_eval_records(args.runs, CANDIDATES_FILE)
        if not by_trace:
            sys.exit(f"No run records found in {args.runs}.")
        failures = {
            row["trace_id"]: row["label"]
            for row in (
                json.loads(line)
                for line in FAILURES_FILE.read_text("utf-8").splitlines()
                if line.strip()
            )
        }
        records = list(by_trace.values())
        if args.limit:
            records = records[: args.limit]
        progress = (
            (lambda i, n: print(f"\r[{i}/{n}]", end="", flush=True, file=sys.stderr))
            if args.llm
            else None
        )
        res = evaluate_forensics(
            records, failures, chunks=chunks, classifier=classifier, on_progress=progress
        )
        if args.llm:
            print("", file=sys.stderr)
        print("\n".join(format_eval(res)))
        return

    traces = load(args.file or trace_file())
    records = load_eval_records(args.runs, CANDIDATES_FILE)
    all_ids = list(dict.fromkeys([*traces.keys(), *records.keys()]))
    if not all_ids:
        sys.exit("No traces or eval runs found. Pass --file <traces.jsonl> or run --eval.")

    if args.trace_id:
        matches = [t for t in all_ids if t.startswith(args.trace_id)]
        if len(matches) != 1:
            sys.exit(f"{len(matches)} traces match {args.trace_id!r}; give a longer prefix.")
        tid = matches[0]
    else:
        tid = list(traces)[-1] if traces else all_ids[-1]

    case = extract_case(tid, traces.get(tid, []), record=records.get(tid), gold_override=args.gold)
    diag = diagnose(case, chunks=chunks, classifier=classifier)
    print("\n".join(format_report(case, diag)))
