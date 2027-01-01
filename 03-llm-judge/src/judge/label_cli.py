"""CLI tools for M1: build, review/edit by hand, and inspect the 100-output ground-truth set.

uv run build-dataset         # build data/labels.jsonl (refuses to overwrite without --force)
uv run label                 # interactive terminal review: inspect sources, mark pass/fail + why
uv run label --split dev     # review only the 70 dev items (keep held-out 30 frozen)
uv run label-stats           # summary of pass/fail balance, 70/30 split & critique themes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from judge.dataset import (
    DEFAULT_DOCS_DIR,
    LABELS_FILE,
    build_initial_dataset,
    load_chunks,
    load_labels,
    save_labels,
    summarize,
    validate_dataset,
)


def main_build(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build the 100-output M1 dataset.")
    parser.add_argument("--out", type=Path, default=LABELS_FILE)
    parser.add_argument("--force", action="store_true", help="overwrite existing labels file")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} already exists; pass --force to rebuild from scratch.")

    rows = build_initial_dataset()
    errors = validate_dataset(rows)
    if errors:
        sys.exit("Dataset validation failed:\n" + "\n".join(errors))

    save_labels(rows, args.out)
    print(f"Wrote {len(rows)} labelled examples to {args.out}\n")
    print("\n".join(summarize(rows)))


def main_stats(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Inspect M1 ground-truth dataset stats.")
    parser.add_argument("--file", type=Path, default=LABELS_FILE)
    args = parser.parse_args(argv)

    rows = load_labels(args.file)
    if not rows:
        sys.exit(f"No labels found at {args.file}. Run `uv run build-dataset` first.")
    errors = validate_dataset(rows)
    if errors:
        sys.exit("Dataset validation failed:\n" + "\n".join(errors))
    print("\n".join(summarize(rows)))


def main_label(argv: list[str] | None = None) -> None:
    """Interactive terminal labeller: inspect retrieved chunks + answer, update label & 'why'."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Review or edit hand labels interactively.")
    parser.add_argument("--file", type=Path, default=LABELS_FILE)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--split", choices=("dev", "test"), default=None)
    parser.add_argument("--only", choices=("pass", "fail"), default=None)
    args = parser.parse_args(argv)

    rows = load_labels(args.file)
    if not rows:
        sys.exit(f"No labels found at {args.file}. Run `uv run build-dataset` first.")

    chunks = load_chunks(args.docs)
    edited = 0
    targets = [
        (i, r)
        for i, r in enumerate(rows)
        if (args.split is None or r["split"] == args.split)
        and (args.only is None or r["label"] == args.only)
    ]

    for pos, (idx, r) in enumerate(targets, 1):
        print("\n" + "=" * 76)
        print(
            f"[{pos}/{len(targets)}] {r['example_id']}  "
            f"split={r['split']}  tenant={r['tenant']}  kind={r['kind']}"
        )
        print("-" * 76)
        print(f"Question : {r['question']}")
        if r.get("expected") is not None:
            print(f"Expected : {r['expected']}")
        else:
            print("Expected : (not in tenant's documents -> should say 'I don't know')")
        print("\nRetrieved chunks:")
        for n, cid in enumerate(r.get("retrieved") or [], 1):
            marker = "*" if cid in (r.get("cited") or []) else " "
            body = chunks.get(cid, "(chunk text unavailable)")
            preview = " ".join(body.split())
            print(f"  [{n}]{marker} {cid}: {preview[:200]}{'...' if len(preview) > 200 else ''}")
        print(f"\nAnswer   : {r['answer']}")
        print(f"\nCurrent  : [{r['label'].upper()}] {r['why']}")

        choice = input("\nAction [k]eep / [p]ass / [f]ail / [q]uit > ").strip().lower()
        if choice == "q":
            break
        if choice in ("", "k"):
            continue
        if choice not in ("p", "f"):
            print("Unrecognised input; keeping current label.")
            continue
        new_label = "pass" if choice == "p" else "fail"
        new_why = input("One-sentence why (enter to keep current) > ").strip()
        rows[idx]["label"] = new_label
        if new_why:
            rows[idx]["why"] = new_why
        save_labels(rows, args.file)
        edited += 1
        print(f"Saved [{new_label.upper()}] {rows[idx]['why']}")

    print(f"\nDone. Edited {edited} example(s) in {args.file}.")
