"""M3 · Judge v1: rubric-based LLM-as-a-Judge with structured Pydantic output.

    uv run judge-eval --split dev --out data/runs/v1-dev.jsonl     # baseline on 70 dev examples
    uv run judge-eval --split dev --limit 5                        # fast spot-check (~45s CPU)
    uv run judge-score data/runs/v1-dev.jsonl --show-misses 10     # agreement, P/R, kappa & misses

Evaluates one (question, retrieved sources, chatbot answer) triple against M2's 4 binary
criteria (`grounded`, `answers_question`, `valid_citation`, `correct_refusal`) using
`shared.llm.stream_chat` with JSON-schema constrained decoding (`temperature=0`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from shared.costs import estimate_cost
from shared.llm import ChatResult, stream_chat

from judge.dataset import DEFAULT_DOCS_DIR, LABELS_FILE, load_chunks, load_labels
from judge.rubric import CRITERION_IDS, RubricJudgement, render_prompt_rubric

DEFAULT_MODEL = "llama3.2:3b"
HOSTED_PRICES = (3.0, 15.0)  # USD per 1M input/output tokens (same reference as labs 00-02)
PROMPT_VERSION = "v1"

ChatFn = Callable[..., ChatResult]

SYSTEM_PROMPT_V1 = f"""You are a strict, fair auditor grading a letting-agency chatbot's reply.

Grade the chatbot's reply against ONLY the numbered retrieved sources using these 4 binary
pass/fail criteria:

{render_prompt_rubric()}

Important rules:
- For EVERY criterion, write one short sentence in `reason` (max 20 words) comparing the
  sources to the reply BEFORE setting `passed` (true or false).
- If the reply is an abstention ("I don't know."), it makes no factual claims: set `grounded`
  and `valid_citation` to true, and evaluate whether abstaining was right under
  `correct_refusal` and `answers_question`.
- If the reply makes factual claims without any [1], [2], ... citation marker, `valid_citation`
  MUST be false.
- Check arithmetic, grace periods, unit types (bedsitter vs 1-bed/2-bed), days/hours, and
  negations carefully. Do not use outside knowledge."""


class JudgeError(Exception):
    """The judge model failed to produce a valid structured RubricJudgement."""


@dataclass(frozen=True)
class JudgeOutcome:
    example_id: str
    judgement: RubricJudgement
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    seconds: float
    cost_usd_hosted: float

    def to_record(self, row: dict[str, Any] | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "example_id": self.example_id,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "predicted": self.judgement.label,
            "failed_criteria": self.judgement.failed_criteria,
            "criteria": {
                cid: {"reason": chk.reason, "passed": chk.passed}
                for cid, chk in self.judgement.checks.items()
            },
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "seconds": round(self.seconds, 2),
            "cost_usd_hosted": round(self.cost_usd_hosted, 6),
        }
        if row is not None:
            rec["split"] = row.get("split")
            rec["human_label"] = row.get("label")
            rec["human_why"] = row.get("why")
            rec["m4_category"] = row.get("m4_category")
        return rec


def build_judge_messages(
    question: str,
    answer: str,
    sources: list[tuple[str, str]],
    *,
    system_prompt: str = SYSTEM_PROMPT_V1,
) -> list[dict[str, str]]:
    if sources:
        src_block = "\n\n".join(
            f"[{i}] ({cid})\n{text}" for i, (cid, text) in enumerate(sources, start=1)
        )
    else:
        src_block = "(no chunks retrieved)"
    user_content = (
        f"Retrieved sources:\n{src_block}\n\n"
        f"Tenant question: {question}\n"
        f"Chatbot reply: {answer}\n\n"
        "Grade all 4 criteria as JSON."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def judge_one(
    example_id: str,
    question: str,
    answer: str,
    sources: list[tuple[str, str]],
    *,
    model: str = DEFAULT_MODEL,
    system_prompt: str = SYSTEM_PROMPT_V1,
    prompt_version: str = PROMPT_VERSION,
    chat: ChatFn = stream_chat,
) -> JudgeOutcome:
    """Run the structured rubric judge on one example and return validated JudgeOutcome."""
    messages = build_judge_messages(question, answer, sources, system_prompt=system_prompt)
    result = chat(
        messages,
        model=model,
        response_format=RubricJudgement.model_json_schema(),
        options={"temperature": 0},
    )
    try:
        judgement = RubricJudgement.model_validate_json(result.text)
    except ValidationError as exc:
        raise JudgeError(f"Invalid judge JSON for {example_id}: {exc}") from exc

    hosted = estimate_cost(result.input_tokens, result.output_tokens, *HOSTED_PRICES)
    return JudgeOutcome(
        example_id=example_id,
        judgement=judgement,
        model=model,
        prompt_version=prompt_version,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        seconds=result.seconds,
        cost_usd_hosted=hosted,
    )


def cohens_kappa(tp: int, fp: int, fn: int, tn: int) -> float:
    """Cohen's kappa for binary pass/fail agreement above chance."""
    n = tp + fp + fn + tn
    if n == 0:
        return 0.0
    p_o = (tp + tn) / n
    p_fail_truth = (tp + fn) / n
    p_fail_pred = (tp + fp) / n
    p_pass_truth = (tn + fp) / n
    p_pass_pred = (tn + fn) / n
    p_e = p_fail_truth * p_fail_pred + p_pass_truth * p_pass_pred
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def score_predictions(
    rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare judge predictions against human labels (positive class = 'fail')."""
    truth_by_id = {r["example_id"]: r for r in rows}
    tp = fp = fn = tn = 0
    criterion_fails: Counter[str] = Counter()
    misses: list[dict[str, Any]] = []
    total_cost = 0.0
    total_in = 0
    total_out = 0
    latencies: list[float] = []

    for pred in predictions:
        eid = pred["example_id"]
        if eid not in truth_by_id:
            continue
        truth = truth_by_id[eid]
        t_fail = truth["label"] == "fail"
        p_fail = pred["predicted"] == "fail"

        if t_fail and p_fail:
            tp += 1
        elif not t_fail and p_fail:
            fp += 1
        elif t_fail and not p_fail:
            fn += 1
        else:
            tn += 1

        if t_fail != p_fail:
            misses.append(
                {
                    "example_id": eid,
                    "kind": truth.get("kind"),
                    "m4_category": truth.get("m4_category"),
                    "human": truth["label"],
                    "judge": pred["predicted"],
                    "failed_criteria": pred.get("failed_criteria", []),
                    "human_why": truth.get("why", ""),
                    "criteria": pred.get("criteria", {}),
                }
            )

        for cid in pred.get("failed_criteria", []):
            criterion_fails[cid] += 1

        total_cost += float(pred.get("cost_usd_hosted") or 0.0)
        total_in += int(pred.get("input_tokens") or 0)
        total_out += int(pred.get("output_tokens") or 0)
        if pred.get("seconds") is not None:
            latencies.append(float(pred["seconds"]))

    n = tp + fp + fn + tn
    agreement = (tp + tn) / n if n else 0.0
    fail_precision = tp / (tp + fp) if (tp + fp) else 0.0
    fail_recall = tp / (tp + fn) if (tp + fn) else 0.0
    fail_f1 = (
        2 * fail_precision * fail_recall / (fail_precision + fail_recall)
        if (fail_precision + fail_recall)
        else 0.0
    )
    kappa = cohens_kappa(tp, fp, fn, tn)
    cost_per_100 = (total_cost / n * 100.0) if n else 0.0
    p50_sec = sorted(latencies)[len(latencies) // 2] if latencies else 0.0

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "agreement": agreement,
        "kappa": kappa,
        "fail_precision": fail_precision,
        "fail_recall": fail_recall,
        "fail_f1": fail_f1,
        "criterion_fails": {cid: criterion_fails[cid] for cid in CRITERION_IDS},
        "tokens_in": total_in,
        "tokens_out": total_out,
        "cost_per_100_hosted": round(cost_per_100, 4),
        "p50_seconds": round(p50_sec, 1),
        "misses": misses,
    }


def format_score(res: dict[str, Any], *, show_misses: int = 0) -> list[str]:
    n = res["n"]
    fails = res["tp"] + res["fn"]
    passes = res["tn"] + res["fp"]
    flagged = res["tp"] + res["fp"]
    agr_n = res["tp"] + res["tn"]
    agr_pct = res["agreement"] * 100
    prec_pct = res["fail_precision"] * 100
    rec_pct = res["fail_recall"] * 100
    lines = [
        f"Judged {n} examples ({fails} human fail, {passes} human pass)",
        f"  agreement with human     {agr_n:>2} / {n} ({agr_pct:.1f}%)",
        f"  Cohen's kappa            {res['kappa']:.3f}",
        f"  precision on 'fail'      {res['tp']:>2} / {flagged} ({prec_pct:.1f}%)",
        f"  recall on 'fail'         {res['tp']:>2} / {fails} ({rec_pct:.1f}%)",
        f"  F1 on 'fail'             {res['fail_f1'] * 100:.1f}%",
        f"  false alarms on 'pass'   {res['fp']:>2} / {passes}",
        f"  cost / 100 (hosted ref)  ${res['cost_per_100_hosted']:.4f}"
        f"  (p50 {res['p50_seconds']:.1f}s/item)",
        "",
        "Criterion failures triggered:",
    ]
    for cid, cnt in res["criterion_fails"].items():
        lines.append(f"  {cid:<20} {cnt:>3}")

    if show_misses and res["misses"]:
        lines += ["", f"Disagreements (showing up to {show_misses} of {len(res['misses'])}):"]
        for m in res["misses"][:show_misses]:
            kind = "FP" if m["human"] == "pass" else "FN"
            crit = ",".join(m["failed_criteria"]) or "none"
            lines.append(
                f"  [{kind}] {m['example_id']:<26} human={m['human']} judge={m['judge']} "
                f"failed=({crit}) | {m['human_why'][:80]}"
            )
    return lines


def load_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text("utf-8").splitlines() if ln.strip()]


def main_eval(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run Judge v1 over labelled Project 01 outputs.")
    parser.add_argument("--labels", type=Path, default=LABELS_FILE)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="dev",
        help="Which split to judge (default: dev, keeping held-out test frozen until M4)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Save per-example verdicts JSONL")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip example_ids already saved in --out and append remaining judgements",
    )
    parser.add_argument("--show-misses", type=int, default=10)
    args = parser.parse_args(argv)

    rows = load_labels(args.labels)
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        sys.exit("No examples matched the selected split.")

    chunks = load_chunks(args.docs)
    predictions: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.resume and args.out.exists():
            predictions = load_predictions(args.out)
            done_ids = {p["example_id"] for p in predictions}
        else:
            args.out.write_text("", encoding="utf-8")

    for i, row in enumerate(rows, 1):
        if row["example_id"] in done_ids:
            continue
        sources = [(cid, chunks[cid]) for cid in row.get("retrieved", []) if cid in chunks]
        outcome = judge_one(
            row["example_id"],
            row["question"],
            row["answer"],
            sources,
            model=args.model,
        )
        rec = outcome.to_record(row)
        predictions.append(rec)
        if args.out:
            with args.out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        mark = "OK" if rec["predicted"] == row["label"] else "MISS"
        print(
            f"[{i:>2}/{len(rows)}] {row['example_id']:<26} "
            f"human={row['label']:<4} judge={rec['predicted']:<4} ({mark}, {rec['seconds']:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

    res = score_predictions(rows, predictions)
    print("\n".join(format_score(res, show_misses=args.show_misses)))
    if args.out:
        print(f"\nSaved {len(predictions)} judgements to {args.out}")


def main_score(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Score a saved judge run against human labels.")
    parser.add_argument("run_file", type=Path)
    parser.add_argument("--labels", type=Path, default=LABELS_FILE)
    parser.add_argument("--show-misses", type=int, default=15)
    args = parser.parse_args(argv)

    rows = load_labels(args.labels)
    preds = load_predictions(args.run_file)
    res = score_predictions(rows, preds)
    print("\n".join(format_score(res, show_misses=args.show_misses)))
