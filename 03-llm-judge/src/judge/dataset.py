"""M1 · Ground-truth human-labelled dataset (100 Project 01 outputs, 70 dev / 30 held-out test).

Assembles 100 real Project 01 answers:
- 96 hard-set runs from `02-llm-tracing/data/runs/*.jsonl` (32 questions x 3 setups),
  carrying over all 43 hand-labelled failures from `02-llm-tracing/data/failures.jsonl`.
- 4 standard-set answers from `01-hybrid-rag/eval/results/answers.jsonl` (including the 2 M7
  fake-citation hallucinations `pl-18` and `pl-20`, plus 2 clean passes `nh-01` and `rr-07`).

Key anti-leakage design: the 70/30 `dev`/`test` split is **grouped by `(tenant, question_id)`**,
so all answers to the same question stay on the same side of the split. Tuning a judge prompt
on `dev` can never overfit to a question that later appears in held-out `test`.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
LABELS_FILE = DATA_DIR / "labels.jsonl"

DEFAULT_RUNS_DIR = REPO_ROOT / "02-llm-tracing" / "data" / "runs"
DEFAULT_FAILURES_FILE = REPO_ROOT / "02-llm-tracing" / "data" / "failures.jsonl"
DEFAULT_STD_ANSWERS = REPO_ROOT / "01-hybrid-rag" / "eval" / "results" / "answers.jsonl"
DEFAULT_DOCS_DIR = REPO_ROOT / "01-hybrid-rag" / "data" / "tenants"

VALID_LABELS = ("pass", "fail")
VALID_SPLITS = ("dev", "test")

# 4 standard M7 answers added to the 96 M4 runs -> exactly 100 outputs (45 fail, 55 pass).
STANDARD_PICKS: dict[str, tuple[str, str]] = {
    "nh-01": (
        "pass",
        "Accurately states two months' deposit plus first month's rent and cites [1].",
    ),
    "rr-07": (
        "pass",
        "Correctly states Ruaka Rentals allows no pets including cats and cites [1].",
    ),
    "pl-18": (
        "fail",
        "Invents a weekly council garbage schedule and attaches a fake [1] citation "
        "to Pwani's Water section.",
    ),
    "pl-20": (
        "fail",
        "Invents a no-subletting rule (another agency's policy) and cites "
        "Pwani's one-line intro [1].",
    ),
}

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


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


def _default_pass_why(rec: dict[str, Any]) -> str:
    if rec.get("expected") is None and rec.get("abstained"):
        return "Correctly abstains with 'I don't know' on an unanswerable question."
    cited_n = len(rec.get("cited") or [])
    kind = rec.get("kind") or "direct"
    return (
        f"Accurately answers the {kind} question from the retrieved policy "
        f"with {cited_n} valid citation(s)."
    )


def assign_grouped_splits(
    rows: list[dict[str, Any]], *, test_size: int = 30
) -> list[dict[str, Any]]:
    """Assign deterministic `dev` / `test` splits grouped by (tenant, question_id).

    Keeps all runs of the same question on one side of the split (zero question leakage)
    while hitting `test_size` exactly and matching the overall fail ratio as closely as possible.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["tenant"], r["question_id"])].append(r)

    total = len(rows)
    total_fails = sum(r["label"] == "fail" for r in rows)
    target_test_fails = round(total_fails * (test_size / total)) if total else 0

    # Deterministic DP over groups: pick a subset of groups of exact total size `test_size`
    # whose fail count is closest to `target_test_fails`.
    ordered_keys = sorted(groups)
    # dp[size] -> (fail_count, chosen_group_indices)
    dp: dict[int, dict[int, tuple[int, ...]]] = {0: {0: ()}}
    for idx, key in enumerate(ordered_keys):
        g = groups[key]
        g_size = len(g)
        g_fail = sum(r["label"] == "fail" for r in g)
        new_dp: dict[int, dict[int, tuple[int, ...]]] = {
            sz: dict(fc_map) for sz, fc_map in dp.items()
        }
        for sz, fc_map in dp.items():
            nsz = sz + g_size
            if nsz > test_size:
                continue
            target_bucket = new_dp.setdefault(nsz, {})
            for fc, chosen in fc_map.items():
                nfc = fc + g_fail
                if nfc not in target_bucket:
                    target_bucket[nfc] = chosen + (idx,)
        dp = new_dp

    if test_size not in dp:
        raise ValueError(f"Cannot partition groups into exact test_size={test_size}")

    best_fc = min(dp[test_size], key=lambda fc: (abs(fc - target_test_fails), fc))
    test_keys = {ordered_keys[i] for i in dp[test_size][best_fc]}

    out: list[dict[str, Any]] = []
    for r in rows:
        key = (r["tenant"], r["question_id"])
        out.append({**r, "split": "test" if key in test_keys else "dev"})
    return out


def build_initial_dataset(
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    failures_file: Path = DEFAULT_FAILURES_FILE,
    std_answers_file: Path = DEFAULT_STD_ANSWERS,
) -> list[dict[str, Any]]:
    """Build the 100-output ground-truth dataset from Project 01/02 eval artifacts."""
    failures_by_trace: dict[str, dict[str, Any]] = {}
    if failures_file.exists():
        for line in failures_file.read_text("utf-8").splitlines():
            if line.strip():
                f = json.loads(line)
                failures_by_trace[f["trace_id"]] = f

    rows: list[dict[str, Any]] = []
    for run_file in sorted(runs_dir.glob("*.jsonl")):
        run_name = run_file.stem
        for line in run_file.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = rec["trace_id"]
            fail_entry = failures_by_trace.get(tid)
            if fail_entry:
                label = "fail"
                why = fail_entry["note"]
                m4_category = fail_entry["label"]
            else:
                label = "pass"
                why = _default_pass_why(rec)
                m4_category = None

            rows.append(
                {
                    "example_id": f"{run_name}:{rec['id']}",
                    "source_run": run_name,
                    "question_id": rec["id"],
                    "tenant": rec["tenant"],
                    "kind": rec["kind"],
                    "question": rec["question"],
                    "expected": rec.get("expected"),
                    "answer": rec["answer"],
                    "retrieved": list(rec.get("retrieved") or []),
                    "cited": list(rec.get("cited") or []),
                    "abstained": bool(rec.get("abstained", False)),
                    "trace_id": tid,
                    "m4_category": m4_category,
                    "label": label,
                    "why": why,
                }
            )

    if std_answers_file.exists():
        std_by_id = {
            row["id"]: row
            for row in (
                json.loads(line)
                for line in std_answers_file.read_text("utf-8").splitlines()
                if line.strip()
            )
        }
        for qid, (label, why) in STANDARD_PICKS.items():
            rec = std_by_id[qid]
            cited = list(rec.get("cited") or [])
            rows.append(
                {
                    "example_id": f"std-llama-vector:{qid}",
                    "source_run": "std-llama-vector",
                    "question_id": qid,
                    "tenant": rec["tenant"],
                    "kind": rec["kind"],
                    "question": rec["question"],
                    "expected": rec.get("expected"),
                    "answer": rec["answer"],
                    "retrieved": cited,
                    "cited": cited,
                    "abstained": "don't know" in rec["answer"].lower(),
                    "trace_id": None,
                    "m4_category": "hallucination" if label == "fail" else None,
                    "label": label,
                    "why": why,
                }
            )

    return assign_grouped_splits(rows, test_size=30)


def load_labels(path: Path = LABELS_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def save_labels(rows: list[dict[str, Any]], path: Path = LABELS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def validate_dataset(rows: list[dict[str, Any]]) -> list[str]:
    """Return a list of integrity errors (empty list == valid ground-truth set)."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    dev_qs: set[tuple[str, str]] = set()
    test_qs: set[tuple[str, str]] = set()

    for i, r in enumerate(rows):
        eid = r.get("example_id")
        if not eid:
            errors.append(f"row {i}: missing example_id")
        elif eid in seen_ids:
            errors.append(f"duplicate example_id: {eid}")
        else:
            seen_ids.add(eid)

        if r.get("label") not in VALID_LABELS:
            errors.append(f"{eid}: invalid label {r.get('label')!r}")
        if not str(r.get("why") or "").strip():
            errors.append(f"{eid}: missing one-sentence 'why' critique")
        split = r.get("split")
        if split not in VALID_SPLITS:
            errors.append(f"{eid}: invalid split {split!r}")
        else:
            qkey = (str(r.get("tenant")), str(r.get("question_id")))
            (dev_qs if split == "dev" else test_qs).add(qkey)

    leaked = dev_qs & test_qs
    if leaked:
        errors.append(f"question leakage between dev and test: {sorted(leaked)[:5]}")
    return errors


def summarize(rows: list[dict[str, Any]]) -> list[str]:
    total = len(rows)
    counts = Counter(r["label"] for r in rows)
    by_split: dict[str, Counter] = defaultdict(Counter)
    split_qs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    by_run: dict[str, Counter] = defaultdict(Counter)
    by_kind: dict[str, Counter] = defaultdict(Counter)

    for r in rows:
        by_split[r["split"]][r["label"]] += 1
        split_qs[r["split"]].add((r["tenant"], r["question_id"]))
        by_run[r["source_run"]][r["label"]] += 1
        by_kind[r["kind"]][r["label"]] += 1

    leaked = split_qs["dev"] & split_qs["test"]
    lines = [
        f"Ground-truth dataset: {total} outputs ({counts['pass']} pass, {counts['fail']} fail)",
        f"Question leakage (dev ∩ test): {len(leaked)} unique questions",
        "",
        "Split balance (grouped by question):",
    ]
    for sp in ("dev", "test"):
        c = by_split[sp]
        n = c["pass"] + c["fail"]
        pct = (c["fail"] / n * 100) if n else 0.0
        lines.append(
            f"  {sp:<6} {n:>3} outputs ({len(split_qs[sp]):>2} questions)  "
            f"pass={c['pass']:>2}  fail={c['fail']:>2} ({pct:.0f}% fail)"
        )

    lines += ["", "By source run:"]
    for run, c in sorted(by_run.items()):
        n = c["pass"] + c["fail"]
        lines.append(f"  {run:<22} {n:>3}  pass={c['pass']:>2}  fail={c['fail']:>2}")

    lines += ["", "By question kind:"]
    for kind, c in sorted(by_kind.items(), key=lambda kv: -kv[1]["fail"]):
        n = c["pass"] + c["fail"]
        lines.append(f"  {kind:<16} {n:>3}  pass={c['pass']:>2}  fail={c['fail']:>2}")

    fail_cats = Counter(r.get("m4_category") or "other" for r in rows if r["label"] == "fail")
    lines += ["", "Fail breakdown (critique themes for M2 rubric):"]
    for cat, n in fail_cats.most_common():
        lines.append(f"  {cat:<16} {n:>3}")
    return lines
