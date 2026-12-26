# JudgeMeter

**Check your AI judge against people before you trust its scores.**

[![CI](https://github.com/omkarbhad/judgemeter/actions/workflows/ci.yml/badge.svg)](https://github.com/omkarbhad/judgemeter/actions/workflows/ci.yml)
![Python 3.11 or newer](https://img.shields.io/badge/python-3.11_or_newer-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![The AI judge agrees with people on core and advanced questions, but not often enough on hard ones](assets/overview.svg)

## Why this exists

Teams now use one AI model to grade another. Is this answer good or bad? The score only
means something if the judge agrees with people, and an average can hide where it doesn't.
A judge can look fine overall and still be unreliable on hard questions, favor longer
answers, or change its mind when you swap the order.

JudgeMeter compares the judge with human labels and shows you where you can trust it.

## What it tells you

| Your question | How it checks |
|---|---|
| Does the judge agree with people? | Agreement and Cohen's κ, with confidence intervals |
| Where does it go wrong? | The same numbers split by topic and difficulty |
| Is it as good as a second person? | Judge agreement next to human-human agreement, for each rubric rule |
| Is it swayed by length, order or wording? | Three bias probes |
| Did my new prompt make it worse? | A run-to-run comparison that can fail your CI |

New to these terms? See the [glossary](#glossary).

## Try it in a minute

You need Python 3.11 or newer. There is nothing to install and no API key.

```bash
git clone https://github.com/omkarbhad/judgemeter && cd judgemeter
make demo
```

Then open `out/report.md`. The demo uses made-up labels and an offline stand-in for the
judge that was built to struggle on hard questions. JudgeMeter should find that weakness.

## Use it on your own data

Save your human labels as a CSV ([columns](#input--output-schemas)) and point JudgeMeter at
any OpenAI-compatible model:

```bash
python3 judgemeter.py --data your.csv --judge openai --model <model> \
    --base-url https://api.openai.com/v1 --out out
```

Put your key in `JUDGEMETER_API_KEY`. A model running on your own machine needs no key.

The rest of this page is the full reference.

## CLI Modes

Every mode accepts `--judge mock` (offline, deterministic) or `--judge openai` (any OpenAI-compatible chat-completions endpoint), and every mode honours `--fail-on-warning`.

### 1. Binary calibration (`--mode binary`, default)

Scores a CSV of human-labeled items, computes bootstrap confidence intervals, slices agreement by `domain` and `difficulty`, runs the verbosity-bias probe, tracks token cost/latency, and exports adjudication examples to `<out>/results.json` and `<out>/report.md`.

```bash
# Offline deterministic mock judge
python3 judgemeter.py --data data/sample.csv --judge mock --out out

# Gate a pipeline: exit code 3 if any WARN or DEFECT finding is reported
python3 judgemeter.py --data data/sample.csv --judge mock --min-slice-agreement 0.85 --fail-on-warning --out out

# Hosted OpenAI-compatible judge (--model is required)
# Key: ~/.config/judgemeter_api_key first, then the JUDGEMETER_API_KEY env var
python3 judgemeter.py --data data/your.csv --judge openai --model <model> \
    --base-url https://api.openai.com/v1 --price-in 0.6 --price-out 2.4 --out out

# Local OpenAI-compatible server (e.g. llama.cpp's llama-server); no API key needed for localhost
python3 judgemeter.py --data data/your.csv --judge openai --model local \
    --base-url http://127.0.0.1:8080/v1 --out out
```

Real-judge behaviour:

- **Unusable outputs are not guessed.** Judge text with no JSON object carrying a string `label` is counted as *unparseable*; a label outside the allowed set (after case-insensitive matching, so `"Good"` is accepted as `good`) is counted as *invalid*. Both are excluded from every agreement statistic and reported under `judge_output_failures`. A failure rate above `--max-failure-rate` is a `DEFECT` finding; any lower non-zero rate is a `WARN`.
- **Retries.** HTTP 429, HTTP 5xx, timeouts and connection errors are retried up to `--max-attempts` times with exponential backoff and jitter; a `Retry-After` header sets the wait when present. Other HTTP errors stop the run.
- **Checkpoint and resume.** Each verdict is appended to a JSONL checkpoint as it arrives (`--checkpoint`, default `<out>/checkpoint_<mode>.jsonl`). Re-running the same command skips calls already in the file. A checkpoint written for a different mode, model or base URL is refused.
- **Keys.** The API key is optional only when `--base-url` points at `localhost`, `127.0.0.1` or `::1`; any other host must use `https` and needs a key.

### 2. Per-criterion calibration (`--mode criterion`)

Evaluates each rubric criterion separately against a dual-annotated human-human ceiling using observed agreement (`po`), Cohen's κ, PABAK, and Gwet's AC1. A κ more than 0.10 below the ceiling is always a `DEFECT`, even on a skewed criterion. `CHECK-BASERATE` (an `INFO` finding) is reported only when the gap is inside that line but κ is low while `po` and PABAK are high.

```bash
# Seeded simulator + rubric rewrite -> re-score loop
python3 judgemeter.py --mode criterion --rewrite --out out

# Your own labels (item,criterion,human1,human2,judge); judge labels are taken as given
python3 judgemeter.py --mode criterion --data path/to/criteria.csv --out out

# Real judge labels each row from the rubric text (CSV adds prompt,response; judge column not needed)
python3 judgemeter.py --mode criterion --data path/to/criteria.csv --judge openai --model <model> \
    --rubric rubric_v1.json --rewrite --rubric-v2 rubric_v2.json --out out
```

The rubric is real text, one entry per criterion (built-ins: `CRITERION_RUBRIC_V1`, `CRITERION_RUBRIC_V2`; override with a JSON object `{"criterion": "text"}`). The real judge receives that text in its system prompt. With `--rewrite` the report shows exactly which criteria changed, the before/after text, and the flag movement. The mock judge's error rate is a programmed function of the number of checklist lines (`- ...`) in each criterion's text, so the mock rewrite loop demonstrates the mechanics, not that checklists fix real judges.

Writes `<out>/criterion_results.json` and `<out>/criterion_report.md`. With `--fail-on-warning`, the gate reads the findings for the last rubric scored (v2 when `--rewrite` is set).

### 3. Position-swap bias probe (`--mode swap`)

Evaluates pairwise order sensitivity by scoring `(A, B)` and `(B, A)` and reporting `position_consistency` and `flip_rate`. A flip rate above `--max-flip-rate` is a `WARN`.

```bash
# Seeded synthetic pairs with a planted first-position bias
python3 judgemeter.py --mode swap --out out

# Real judge on your pairs (id,prompt,response_a,response_b)
python3 judgemeter.py --mode swap --data pairs.csv --judge openai --model <model> --out out
```

Writes `<out>/swap_results.json`.

### 4. Run-to-run regression diff (`--mode diff`)

Compares two binary calibration `results.json` runs (`--baseline` vs `--candidate`), reporting agreement and κ deltas, newly degraded or resolved slices, cost deltas, and an overall verdict (`IMPROVED`, `UNCHANGED`, or `REGRESSED`). Under `--fail-on-warning`, exits with code `3` if Cohen's κ drops by more than `--max-kappa-drop` (default `0.05`) or any new slice degrades.

```bash
python3 judgemeter.py --mode diff --baseline out/run_a/results.json \
    --candidate out/run_b/results.json --fail-on-warning --out out/diff
```

Writes `<out>/diff_results.json` and `<out>/diff_report.md` (Python API: `judgemeter.compare_runs(baseline, candidate)`).

### Reword (wording-sensitivity) probe (`examples/reword_probe.py`)

A judge that keys on surface form instead of content changes its mind when the same answer
is re-worded. The probe builds deterministic, meaning-preserving variants of each response
(filler removal, fixed-pair synonym swaps, a neutral prefix, whitespace normalization),
judges every variant, and reports the flip rate versus the original verdict as
`wording_sensitivity` in `out/reword_results.json`. Near zero means verdicts track content;
a high share means re-wording alone moves judgments — the failure mode public 2026 audits
show when judge false-approval rates collapse under paraphrase. The invariant judge and the
surface-keyed judge are both exercised in `tests/test_reword.py`, so the detector itself is
verified, not asserted.

### Verbosity probe

Response length often correlates with the true label (good answers tend to be longer), so comparing lengths by verdict alone confuses that correlation with bias. The probe first splits items by human label; inside each stratum it compares the judge's pass rate on the longer half with the shorter half. A gap of at least `0.15` in any stratum with 10 or more items per half is a `WARN`.

### Rogan-Gladen Bias-Adjusted Rate & Budget Allocation (Python API)

- `judgemeter.bias_adjusted_rate(p_obs, tpr, tnr, n_test, m0, m1, alpha=0.05)` implements the Rogan-Gladen correction and confidence interval described by Lee et al. (2025) using only Python's standard library (`statistics.NormalDist`), returning `{"point": <float>, "ci_low": <float>, "ci_high": <float>, "alpha": <float>}`.
- `judgemeter.optimal_calibration_allocation(p_obs, tpr, tnr, budget)` computes the Neyman-optimal `(m_pos, m_neg)` split of a human-labeling budget that minimizes the calibration-set variance of the bias-adjusted rate estimator.

## What Broke in Review & What I Hardened

- **Unparseable outputs silently inflated TNR:** malformed or out-of-schema judge responses previously fell back to `bad`, hiding broken prompts behind an artificial true-negative rate. They are now excluded from all agreement metrics, counted under `judge_output_failures`, and flagged as `WARN` or `DEFECT`.
- **Skewed base-rate notes masked real rubric defects:** `CHECK-BASERATE` previously preempted the ceiling-gap check on skewed criteria. The ceiling-gap check now runs first so any criterion far below the human-human ceiling is always flagged `DEFECT`.
- **Unconditioned verbosity probe confused label correlation with bias:** comparing response length by verdict alone tripped on unbiased judges whenever good answers were longer than bad ones. The probe now conditions on the human label first and compares longer vs. shorter halves inside each stratum.

## Input & Output Schemas

### Binary CSV Input (`--mode binary`)

Required columns:
- `id`: unique item identifier (duplicate ids are rejected with their row numbers)
- `domain`: first slice axis (e.g., `coding`, `finance`, `clinical`, `legal`)
- `difficulty`: second slice axis (e.g., `core`, `advanced`, `hard`)
- `prompt`: input prompt
- `response`: model response to grade
- `human_label`: ground truth (`good` or `bad`)
- `reference` *(optional)*: reference answer

### Per-Criterion CSV Input (`--mode criterion --data ...`)

Required columns: `item,criterion,human1,human2,judge` where `human1`, `human2`, and `judge` are `pass` or `fail`. With `--judge openai`, `judge` is not needed and `prompt,response` are required. Each `(item, criterion)` pair must be unique.

### Pairs CSV Input (`--mode swap --data ...`)

Required columns: `id,prompt,response_a,response_b`; ids must be unique.

### Outputs

`results.json` carries `"schema": "judgemeter.results/1"`; `criterion_results.json` and `swap_results.json` carry their own schema ids. The JSON is strict: undefined metrics (such as TNR when there are no human-bad items) are written as `null` and listed with a reason under `undefined_metrics`. Every file has a `findings` list of `{code, level, detail}` with level `DEFECT`, `WARN` or `INFO`. The full contract (required keys and types) is in [DESIGN.md](DESIGN.md#output-contract).

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Passed |
| `1` | Input or runtime error (invalid CSV, missing API key, judge endpoint failure after retries) |
| `2` | Usage error (bad or conflicting command-line arguments, e.g. `--judge openai` without `--model`) |
| `3` | Gate tripped (`--fail-on-warning` and at least one `WARN` or `DEFECT` finding) |

## Glossary

- **TPR (true positive rate)**: of the items humans labelled `good`, the share the judge also called `good`.
- **TNR (true negative rate)**: of the items humans labelled `bad`, the share the judge also called `bad`. A low TNR means defective outputs pass.
- **Cohen's κ (kappa)**: agreement between two raters corrected for the agreement expected by chance from each rater's label frequencies.
- **Base rate**: how common a label is, e.g. the share of items that pass a criterion. When one label dominates, chance agreement is high and κ drops even if raters rarely disagree.
- **PABAK**: prevalence-and-bias-adjusted kappa, `2 × observed agreement − 1`; it is κ computed as if both labels were equally common.
- **AC1 (Gwet's AC1)**: a chance-corrected agreement coefficient whose chance term stays small under skewed base rates, so it is more stable than κ there.
- **Ceiling (human-human ceiling)**: the agreement between two human annotators on the same items; a judge is not expected to agree with a human more than humans agree with each other.
- **Rogan-Gladen estimator**: corrects an observed positive rate for a classifier's known TPR and TNR: `(p_obs + TNR − 1) / (TPR + TNR − 1)`.

## References

- Lee et al. (2025), "How to Correctly Report LLM-as-a-Judge Evaluations", arXiv:2511.21140 — Rogan-Gladen correction and confidence interval used by `bias_adjusted_rate`.
- Shi et al., "Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge", arXiv:2406.07791 — position consistency under response swapping.

## What This Does Not Do

- **Not a full eval runner or prompt optimizer**: `judgemeter` audits the grader; it does not orchestrate model rollouts or rewrite prompts automatically.
- **Cannot detect correlated human + judge blind spots**: if both humans and judge agree on a wrong answer, agreement metrics will not catch it.
- **Does not replace fresh held-out human batches**: iterating on a rubric against the same calibration set overfits the grader. See [DESIGN.md](DESIGN.md) for the full threat model and failure modes.

## Development

```bash
make lint   # syntax + AST check + public-doc hygiene check
make test   # unit, core-claim, and golden-report tests
make demo   # regenerate the sample corpus and write all demo reports into out/ (gitignored)
```

## Similar tools

- [judgemeter on PyPI (aman-singh01)](https://pypi.org/project/judgemeter/) — separate project with the same name covering human agreement, position bias, and self-consistency; this repo adds per-criterion human-ceiling checks, wording-sensitivity and verbosity probes, Rogan-Gladen adjustment, and CI gating.
- [bengodgart/llm-judge-calibration](https://github.com/bengodgart/llm-judge-calibration) — stdlib-only judge calibration with Cohen's κ, CIs, and position/verbosity probes; this repo adds per-criterion human-ceiling comparison, Rogan-Gladen bias adjustment, and a wording-sensitivity probe.
- [christianmacion/judge-harness](https://github.com/christianmacion/judge-harness) — rubric eval harness validating judges against human labels with κ, bootstrap CIs, and swap flip rate; this repo also includes a CLI CI gate (`--fail-on-warning`), run-to-run diffs, and Neyman budget allocation.
- [Judgewright by Nor AI](https://judge.norai.tech/tools/judgewright) — browser tool for pasting judge verdicts next to human labels; this repo runs offline in Python with checkpoint/resume for OpenAI-compatible endpoints.
- [MLflow LLM Judge Calibration](https://mlflow.org/articles/llm-judge-calibration/) — calibration workflows integrated with the MLflow tracking platform; this repo has zero runtime dependencies and needs no server.

## How the Three Projects Fit Together

- **[`judgemeter`](https://github.com/omkarbhad/judgemeter)** *(this repo)* — calibrates the LLM judge itself against human labels before you trust its scores.
- **[`tracegrade`](https://github.com/omkarbhad/tracegrade)** — audits agent execution trajectories for process failures (such as grader-peeking or reward hacking) that final-answer grading misses.
- **[`lendbench`](https://github.com/omkarbhad/lendbench)** — domain benchmark that ties the pipeline together; see `lendbench/examples/end_to_end_pipeline.py` for an end-to-end integration example.

## License

MIT — see [LICENSE](LICENSE).
