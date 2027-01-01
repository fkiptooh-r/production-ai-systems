"""M2 · Binary pass/fail rubric distilled from M1's dev-split critiques.

    uv run rubric              # print the 4 binary criteria + dev critique coverage audit
    uv run rubric --schema     # print the Pydantic JSON schema used by M3's judge

Why 4 binary pass/fail criteria instead of a 1-10 score:
- Binary checks map 1-to-1 to real failure modes observed in the 31 dev-split critiques.
- Overall verdict is strict conjunction (`all(criteria)`): a grounded answer with no citation
  still fails `valid_citation`; a cited answer that flips yes/no still fails `answers_question`.
- Each criterion emits `reason` *before* `passed` in the JSON schema (lesson from 02 M5) and
  every field is required with no defaults (lesson from 00 M3).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from judge.dataset import LABELS_FILE, load_labels


@dataclass(frozen=True)
class Criterion:
    id: str
    question: str
    pass_rule: str
    fail_rule: str
    dev_examples: tuple[str, ...]


RUBRIC: tuple[Criterion, ...] = (
    Criterion(
        id="grounded",
        question="Is every fact, number, rule and condition strictly supported by the sources?",
        pass_rule=(
            "Every claim, figure, date, grace period, and condition matches the retrieved chunks "
            "(or the answer abstains)."
        ),
        fail_rule=(
            "Invents a rule, fee, or formula not in any source, OR misreads a condition, grace "
            "period, time range, unit type, or calculation stated in the sources."
        ),
        dev_examples=(
            "pl-h07: invents a daily late fee (10%/30) when policy has a flat 10% fee.",
            "rr-h01: skips grace period to the 5th (counts 7 days / KES 3,500 instead of 1,500).",
            "pl-h11: says 8am is outside rush hour when source says 7am-9am can take 45 min.",
        ),
    ),
    Criterion(
        id="answers_question",
        question="Does the reply directly and consistently answer what the tenant actually asked?",
        pass_rule=(
            "Directly answers the user's scenario without contradicting itself (including "
            "correcting a false premise when the sources contradict it), or rightly abstains."
        ),
        fail_rule=(
            "Flips yes/no against its own quoted source, answers the wrong unit/condition, or "
            "replies with bare citation markers (e.g. '[1]') and no real text."
        ),
        dev_examples=(
            "rr-h02: opens 'Yes, you pay for water' then quotes 'included in rent for bedsitters'.",
            "rr-h04: opens 'No' then states residents use their own gate key after 11pm.",
            "rr-h05: says 'Yes, on Sunday morning from 2pm to 5pm' (self-contradictory).",
        ),
    ),
    Criterion(
        id="valid_citation",
        question="Does every non-abstaining factual answer cite valid, supporting [n] chunk(s)?",
        pass_rule=(
            "Contains at least one in-range [n] marker pointing to a chunk that actually backs "
            "the claim, OR abstains cleanly ('I don't know.') when unanswerable."
        ),
        fail_rule=(
            "Gives a factual answer with no [n] citation, cites an out-of-range [n], or attaches "
            "[n] to an unrelated chunk that does not support the claim."
        ),
        dev_examples=(
            "rr-h05 / pl-h02 / pl-h10: factually right answer, but omitted required [n] citation.",
            "pl-18 / pl-20: attached [1] to an unrelated Water / intro chunk.",
        ),
    ),
    Criterion(
        id="correct_refusal",
        question="Did it say 'I don't know' if and only if the sources cannot answer the question?",
        pass_rule=(
            "Refuses when no retrieved source covers the topic, AND does not refuse when sources "
            "contain the rule or directly contradict a false premise in the question."
        ),
        fail_rule=(
            "Says 'I don't know' despite the answer (or premise correction) being in the sources, "
            "OR answers/guesses instead of refusing when the topic is absent from the sources."
        ),
        dev_examples=(
            "rr-h08: says 'I don't know' to 'when is app fee refunded?' when source says no fee.",
            "pl-h08: refuses M-Pesa paybill instead of stating rent is bank transfer only.",
            "rr-h07: refuses subletting question even though 'not allowed' was retrieved.",
        ),
    ),
)

CRITERION_IDS: tuple[str, ...] = tuple(c.id for c in RUBRIC)

# Maps M4 failure categories observed in dev to the primary binary rubric criterion that catches
# them. Used to audit rubric coverage on dev without peeking at held-out test.
CATEGORY_TO_CRITERIA: dict[str, tuple[str, ...]] = {
    "hallucination": ("grounded",),
    "ignored_context": ("grounded", "answers_question"),
    "format_error": ("valid_citation",),
    "wrong_refusal": ("correct_refusal",),
}


class CriterionCheck(BaseModel):
    """One binary rubric decision: reason FIRST, then boolean pass/fail."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(description="One short sentence comparing the retrieved sources to reply.")
    passed: bool = Field(description="True if the answer meets this criterion, False otherwise.")


class RubricJudgement(BaseModel):
    """Structured output for M3's LLM judge: every field required, no defaults."""

    model_config = ConfigDict(extra="forbid")

    grounded: CriterionCheck
    answers_question: CriterionCheck
    valid_citation: CriterionCheck
    correct_refusal: CriterionCheck

    @property
    def checks(self) -> dict[str, CriterionCheck]:
        return {cid: getattr(self, cid) for cid in CRITERION_IDS}

    @property
    def failed_criteria(self) -> list[str]:
        return [cid for cid, chk in self.checks.items() if not chk.passed]

    @property
    def overall_passed(self) -> bool:
        return not self.failed_criteria

    @property
    def label(self) -> str:
        return "pass" if self.overall_passed else "fail"


def render_prompt_rubric() -> str:
    """Format the 4 binary criteria for inclusion in M3's judge system prompt."""
    blocks = []
    for i, c in enumerate(RUBRIC, 1):
        blocks.append(
            f"{i}. {c.id}: {c.question}\n   - PASS: {c.pass_rule}\n   - FAIL: {c.fail_rule}"
        )
    return "\n\n".join(blocks)


def expected_failed_criteria(row: dict[str, Any]) -> list[str]:
    """Derive which rubric criterion/criteria a dev failure critique maps to."""
    if row.get("label") != "fail":
        return []
    why = str(row.get("why") or "").lower()
    cat = row.get("m4_category")
    triggered: list[str] = []

    if cat == "hallucination" or "invent" in why:
        triggered.append("grounded")
    if cat == "ignored_context":
        # Self-contradictory yes/no flips hit answers_question; misread rules/math hit grounded.
        if any(k in why for k in ("contradict", "opens with", "answer is yes")):
            triggered.append("answers_question")
        triggered.append("grounded")
    if cat == "wrong_refusal" or "refused" in why:
        triggered.append("correct_refusal")
    if cat == "format_error" or "no citation" in why or "fake" in why:
        triggered.append("valid_citation")
    if "no words" in why or "bare citation" in why:
        triggered.append("answers_question")

    if not triggered and cat in CATEGORY_TO_CRITERIA:
        triggered.extend(CATEGORY_TO_CRITERIA[cat])

    # Deduplicate preserving canonical RUBRIC order
    return [cid for cid in CRITERION_IDS if cid in triggered]


def audit_dev_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every dev-split failure is covered by >= 1 binary rubric criterion."""
    dev_fails = [r for r in rows if r.get("split") == "dev" and r.get("label") == "fail"]
    counts: Counter[str] = Counter()
    uncovered: list[str] = []
    multi_hit = 0

    for r in dev_fails:
        hits = expected_failed_criteria(r)
        if not hits:
            uncovered.append(str(r.get("example_id")))
        else:
            if len(hits) > 1:
                multi_hit += 1
            for cid in hits:
                counts[cid] += 1

    return {
        "dev_failures": len(dev_fails),
        "covered": len(dev_fails) - len(uncovered),
        "uncovered": uncovered,
        "multi_criterion_failures": multi_hit,
        "by_criterion": {cid: counts[cid] for cid in CRITERION_IDS},
    }


def format_rubric_report(audit: dict[str, Any] | None = None) -> list[str]:
    lines = ["Binary Judge Rubric (4 pass/fail criteria; overall = PASS iff all 4 pass)", "=" * 76]
    for i, c in enumerate(RUBRIC, 1):
        lines += [
            f"\n{i}. {c.id}",
            f"   Q   : {c.question}",
            f"   PASS: {c.pass_rule}",
            f"   FAIL: {c.fail_rule}",
        ]
    if audit is not None:
        cov, tot = audit["covered"], audit["dev_failures"]
        pct = (cov / tot * 100) if tot else 0.0
        lines += [
            "",
            "=" * 76,
            f"Dev critique coverage (held-out test untouched): {cov}/{tot} ({pct:.0f}%)",
            f"Multi-criterion failures in dev: {audit['multi_criterion_failures']}",
            "",
            "Failures caught per criterion (a failure can trigger > 1):",
        ]
        for cid, n in audit["by_criterion"].items():
            lines.append(f"  {cid:<20} {n:>3}")
    return lines


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Inspect the M2 binary judge rubric.")
    parser.add_argument("--file", type=Path, default=LABELS_FILE)
    parser.add_argument("--schema", action="store_true", help="print M3 JSON schema and exit")
    args = parser.parse_args(argv)

    if args.schema:
        print(json.dumps(RubricJudgement.model_json_schema(), indent=2))
        return

    rows = load_labels(args.file)
    audit = audit_dev_coverage(rows) if rows else None
    print("\n".join(format_rubric_report(audit)))
