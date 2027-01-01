# 03 · Output Arbitration (LLM-as-a-Judge)

**Goal:** automatically grade LLM outputs in a way you can **trust** (because it agrees with your own labels), then use it to pick the best answer among candidates and to gate changes in CI.
**Time:** 2–3 weeks.
**Status:** 🟨 In progress · M1–M3 done · tracked in the [03 milestone](https://github.com/fkiptooh-r/production-ai-systems/milestone/4) (#37–#43)

## What you'll learn
- Why human labels come first, and how to write useful critiques
- Writing rubrics with binary pass/fail criteria (more reliable than 1–10 scores)
- Measuring judge quality: agreement, precision/recall on failures
- Judge biases: position, length, self-preference
- Pairwise comparison vs. direct scoring
- Running evals in CI

## Milestones

- [x] **M1 · Label by hand first.** Take 100 outputs from project 01. Mark each pass/fail and write *one sentence why*. This is your ground truth. Don't skip it.
- [x] **M2 · Rubric.** Turn your "why" sentences into 3–5 binary criteria, e.g. *grounded in context? answers the actual question? cites a source? correct refusal?*
- [x] **M3 · Judge v1.** A prompt with the rubric + structured output: `{criterion: pass/fail, reason}`. Run it on the 100 labelled examples.
- [ ] **M4 · Validate.** Measure agreement with your labels and precision/recall on the *fail* class. Iterate the prompt on 70 examples, then report results on the 30 held-out examples.
- [ ] **M5 · Bias checks.** Swap A/B order in pairwise mode; test whether longer answers win unfairly; try a judge from a different model family than the generator.
- [ ] **M6 · Arbitration system.** Generate N candidates (different prompts, models or temperatures), judge them, return the winner. Log close calls to a human review queue.
- [ ] **M7 · CI gate.** A GitHub Action runs the eval suite when prompts change and fails if the pass rate drops more than X%.

## How to run

```bash
cd 03-llm-judge
uv sync
uv run label-stats             # pass/fail balance, 70/30 grouped split & critique themes
uv run label --split dev       # inspect sources + edit hand labels interactively (keeps test frozen)
uv run rubric                  # print the 4 binary criteria + dev critique coverage audit
uv run rubric --schema         # inspect the Pydantic JSON schema for M3's judge
uv run judge-eval --split dev --limit 5                           # fast live spot-check (Ollama)
uv run judge-eval --split dev --out data/runs/v1-dev.jsonl        # full 70-item dev baseline
uv run judge-score data/runs/v1-dev.jsonl --show-misses 15        # score a saved run (offline)
uv run pytest -v               # validates dataset, rubric schema & judge scoring/parsing
```

## Results

### M1 · Hand-labelled ground truth ([`data/labels.jsonl`](data/labels.jsonl), 100 Project 01 outputs)

Built from all **96** hard-set answers (`02-llm-tracing/data/runs/*.jsonl`, carrying over the
43 hand-labelled failures and critiques from `02` M4) plus **4** standard M7 answers from
`01-hybrid-rag/eval/results/answers.jsonl` (the 2 fake-citation hallucinations `pl-18`/`pl-20`
and 2 clean passes `nh-01`/`rr-07`):

| Split | Outputs | Unique questions | Pass | Fail | Fail rate |
|-------|--------:|-----------------:|-----:|-----:|----------:|
| **dev** (prompt iteration) | 70 | 24 | 39 | 31 | 44% |
| **test** (held-out, frozen) | 30 | 12 | 16 | 14 | 47% |
| **Total** | **100** | **36** | **55** | **45** | **45%** |

- **Zero question leakage (`dev ∩ test = 0`):** splits are grouped by `(tenant, question_id)`
  so every model run of a given question stays on one side of the split. Tuning prompts or
  few-shot examples on `dev` can never leak into the held-out 30.
- **Critique themes emerging for M2's binary rubric (45 fails):** `ignored_context` 15 ·
  `format_error` 15 · `wrong_refusal` 10 · `hallucination` 5.

### M2 · Binary rubric ([`src/judge/rubric.py`](src/judge/rubric.py), distilled from `dev` only)

Four orthogonal **binary pass/fail** criteria (overall verdict = `PASS` iff all 4 pass),
designed from the 31 `dev` failure critiques while keeping the 30 held-out `test` examples
untouched:

| Criterion | What it checks (PASS / FAIL) | `dev` failures caught |
|---|---|---:|
| `grounded` | Every fact, number, grace period, and condition is strictly supported by retrieved chunks (no invented rules or misread math) | 15 |
| `answers_question` | Directly and consistently answers the tenant's scenario without self-contradiction or bare-citation replies | 5 |
| `valid_citation` | Every non-abstaining factual answer includes valid `[n]` marker(s) pointing to supporting chunks | 10 |
| `correct_refusal` | Says `"I don't know"` iff the sources cannot answer (nor contradict a false premise in) the question | 7 |

- **Coverage on `dev`:** **31 / 31 (100%)** of `dev` failures trigger at least one criterion
  (6 trigger multiple criteria, e.g., flipping yes/no while contradicting the quoted source).
- **Schema hardened for M3:** `RubricJudgement` puts `reason` *before* `passed` on every
  criterion (`02` M5 lesson), marks every field required with no defaults (`00` M3 lesson),
  and forbids extra fields (`extra="forbid"`). Pinned by 7 tests in
  [`tests/test_rubric.py`](tests/test_rubric.py).

### M3 · Judge v1 baseline ([`src/judge/judge.py`](src/judge/judge.py), [`data/runs/v1-dev.jsonl`](data/runs/v1-dev.jsonl))

First end-to-end rubric judge (`llama3.2:3b`, `temperature=0`, JSON-schema constrained
decoding, **0 / 70** schema parse failures). Evaluated on the **70 `dev` examples only** so
the 30 held-out `test` examples stay completely blind until M4's final validation.
(A 4-failure pilot comparing local models showed `qwen2.5:1.5b` caught only **1/4** failures
vs **3/4** for `llama3.2:3b`, so `llama3.2:3b` is the default judge.)

| Metric (`dev`, n = 70 · 31 fail, 39 pass) | Judge v1 (`llama3.2:3b`) |
|---|---:|
| Agreement with human labels | **41 / 70 (58.6%)** |
| Cohen's kappa | **0.215** |
| Recall on `fail` | **27 / 31 (87.1%)** |
| Precision on `fail` | **27 / 52 (51.9%)** |
| F1 on `fail` | **65.1%** |
| False alarms on `pass` | **25 / 39 (64.1%)** |
| Cost / 100 judgements (hosted $3/$15 ref) | **$0.5272** |
| Median latency (CPU) | **35.4 s / item** |

**What v1 already gets right — and the exact failure modes M4 will fix:**
- **High failure recall (87.1%):** v1 caught 27 of 31 real failures; only 4 false negatives
  slipped through (all 3 runs of `pl-h08` where the chatbot refused an M-Pesa question
  instead of stating "bank transfer only", plus `hard-llama-vector:rr-h04`).
- **Over-triggering false alarms (25 / 39 passes flagged as `fail`):**
  1. **Abstention trap (7 FPs):** despite the prompt rule, `llama3.2:3b` still penalised
     valid `"I don't know."` replies on `valid_citation` / `answers_question` (`nh-h10`,
     `pl-h09`, `rr-h09`).
  2. **Strict conjunction + cascading criterion failures:** on 20+ false alarms, one doubt
     in `grounded` or `answers_question` spilled across `valid_citation` (23 FPs) and
     `correct_refusal` (20 FPs), showing `llama3.2:3b` needs deterministic citation/refusal
     guards and few-shot calibration examples in **M4**.

## Results to report

| Metric | Value |
|--------|-------|
| Judge agreement with my labels (held-out) | |
| Precision on "fail" | |
| Recall on "fail" | |
| Position bias (A/B swap flip rate) | |
| Cost per 100 judgements | |

## Done when
- You can state "my judge agrees with me X% of the time on held-out data"
- The CI gate works on a deliberate bad prompt change (show it failing in a PR)

## Ethics note
For grading anything that affects people (student marks, listing removals), keep a human in the loop and let people appeal. Use the judge to triage and assist, not as the final say.

## Resources
See [docs/RESOURCES.md → LLM-as-a-Judge](../docs/RESOURCES.md#03--llm-as-a-judge--evals).
