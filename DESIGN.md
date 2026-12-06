# Design — judgemeter

## Problem

Teams adopt LLM-as-a-judge graders to scale evaluation, then treat raw judge pass rates as ground truth without measuring where the judge disagrees with humans. Aggregate accuracy or a single Cohen's κ hides three recurring production failures:

1. **Slice blindness**: A judge looks strong overall while failing on a specific domain or difficulty tier.
2. **Asymmetric error costs**: False passes (low TNR on `bad`) leak defective outputs or poison reward signals, whereas false fails (low TPR on `good`) waste human adjudication time.
3. **Judge artifacts**: Verbosity preference, pairwise position bias, and prevalence skew (where Cohen's κ collapses on rare-failure criteria even when raters agree).

`judgemeter` measures these failure modes directly against held-out human labels before a judge is trusted to score a benchmark or training loop.

## Architecture & Key Decisions

- **Strictly stdlib-only runtime**: `judgemeter.py` uses only the Python standard library (`csv`, `json`, `math`, `random`, `statistics`, `urllib.request`, `zlib`, `argparse`, `dataclasses`). Zero third-party runtime dependencies keeps the harness auditable, fast to drop into any CI pipeline, and immune to dependency churn.
- **Deterministic simulation and resampling**: Synthetic fixtures and bootstrap confidence intervals use explicit seeds (`zlib.crc32` rather than Python's salted `hash()`), so local verification runs are reproducible across processes and platforms.
- **Three first-class calibration modes in one CLI**:
  - `binary` (default): confusion matrix, overall agreement, Cohen's κ, bootstrap CIs, TPR/TNR asymmetry, per-slice agreement with configurable `--min-slice-agreement` and `--fail-on-warning` gating (exit code `3`), verbosity-bias probe conditioned on the human label, cost/latency ledger, and disagreement queue export.
  - `criterion`: per-rubric-criterion agreement, Cohen's κ, PABAK, and Gwet's AC1 compared against the human-human ceiling, separating genuine rubric defects (`DEFECT`) from skewed base-rate artifacts (`CHECK-BASERATE`). The κ-gap test runs first, so a gap past the `DEFECT` line is never relabelled as a base-rate artifact.
  - `swap`: pairwise position-swap consistency (`judge(A, B)` vs `judge(B, A)`) to quantify order sensitivity (`flip_rate`).
- **Every mode honours `--judge`**: the real judge labels binary items, per-criterion rows (from the rubric text for that criterion) and both orders of each pair. Flag combinations that cannot apply are rejected as usage errors (exit `2`) instead of being ignored.
- **Real-judge calls are retried and checkpointed**: 429/5xx/network errors are retried with exponential backoff and jitter (honouring `Retry-After`), up to `--max-attempts`; each result is appended to a JSONL checkpoint and an identical re-run resumes from it. The transport is a plain function, so tests drive it with a fake or a local HTTP server.
- **Unusable judge output is counted, not guessed**: unparseable output and labels outside the allowed set are excluded from agreement statistics and reported with a rate; above `--max-failure-rate` the run reports a `DEFECT`.
- **The rubric is a real artifact**: per-criterion rubric text is what the real judge receives. The mock criterion judge's error rate is computed from that text (fewer concrete checklist items, more errors), which makes the rewrite loop mechanically real while being explicit that the mock cannot show a checklist helps a real judge.
- **Rogan-Gladen bias-adjusted estimator (`bias_adjusted_rate`)**: Implements the Lee et al. (2025) Rogan-Gladen point estimator and smoothed plug-in confidence interval using `statistics.NormalDist().inv_cdf`, accounting for uncertainty in both the test set and the calibration set (`m0`, `m1`) without requiring `scipy` or `numpy`.
- **Safe credential resolution**: `load_api_key()` reads `~/.config/judgemeter_api_key` first and falls back to `JUDGEMETER_API_KEY`, avoiding committed `.env` files. The key is optional only for a localhost `--base-url`; remote endpoints must use `https`. The key is never written to checkpoints, reports or logs.

## Rejected Alternatives

### 1. Building on a heavy evaluation framework (e.g., Inspect, DeepEval, or Ragas)
- **Why rejected**: Full eval frameworks bring large dependency trees, opinionated task abstractions, and framework-specific config formats. Teams often already have an eval runner and only need a small, transparent statistical gate for their grader. Keeping `judgemeter` as a single stdlib module makes it trivial to inspect, embed, or invoke as a standalone CLI gate.

### 2. Reporting only aggregate accuracy and Cohen's κ
- **Why rejected**: Aggregate metrics mask degraded slices (such as hard-tier items) and fail under imbalanced criteria (such as safety checks with rare failures, where κ drops sharply despite high observed agreement). Pairing per-slice thresholds with PABAK, Gwet's AC1, human-human ceilings, and bias probes prevents both false confidence and wasted rubric rewrites.

## Threat Model (What `judgemeter` Does Not Catch)

- **Correlated human + judge errors**: If both human annotators and the LLM judge share the same misconception, agreement will look artificially high.
- **Annotator drift or poor label quality**: `judgemeter` treats `human_label` as ground truth in binary mode. Single-annotator noise is invisible unless dual-annotated human-human ceilings are collected (`--mode criterion`).
- **Prompt or benchmark leakage**: If a judge has memorized benchmark items or cues, calibration on those items will not transfer to unseen production traffic.
- **Rubric overfitting**: Iterating on a judge prompt against the same calibration set inflates agreement; every rubric or model change must be re-validated on a fresh held-out human batch.

## Failure Modes & Mitigations

| Failure mode | Mitigation |
|---|---|
| Malformed CSV or unexpected labels silently skew metrics | Strict schema validation in `load_items` / `load_criterion_rows` raises `ValueError` and exits `1`. |
| Unparseable or invalid judge output inflates TNR (a broken judge looks like a strict one) | Such outputs are excluded from agreement statistics, counted under `judge_output_failures`, and a rate above `--max-failure-rate` is a `DEFECT`. |
| One rate-limit response or crash loses a paid run | Bounded retries with backoff for 429/5xx/timeouts; verdicts are checkpointed to JSONL as they arrive and an identical re-run resumes. |
| Duplicate item ids silently collapse verdicts | `load_items` rejects duplicate ids with both row numbers. |
| NaN metrics produce invalid JSON | Output is written with `allow_nan=False`; undefined metrics become `null` and are listed in `undefined_metrics`. |
| Degraded slice goes unnoticed in CI | `--min-slice-agreement` flags low slices in `results.json` and `report.md`; `--fail-on-warning` exits `3` (distinct from argparse's usage code `2`). |
| Rogan-Gladen denominator collapses (`tpr + tnr <= 1`) | `bias_adjusted_rate` validates `tpr + tnr > 1.0` and raises `ValueError` instead of emitting nonsensical rates. |
| Eval numbers drift or leak into public docs | `scripts/check_hygiene.py` runs in `make lint` and CI to reject hardcoded eval figures, emails, and secrets in public docs. |

## Output contract

All JSON outputs are strict JSON (no `NaN`/`Infinity`). Consumers should check `schema` first; a change to required keys or their types bumps the version suffix. Values marked `|null` are `null` when the metric is undefined for the data, and every such value is listed in `undefined_metrics`.

Common to every file:

| key | type |
|---|---|
| `schema` | string |
| `findings` | list of `{"code": str, "level": "DEFECT"\|"WARN"\|"INFO", "detail": str}` (criterion findings add `criterion`, `rubric`) |
| `undefined_metrics` | list of `{"path": str, "reason": str}` |

`--fail-on-warning` trips (exit `3`) on any finding with level `WARN` or `DEFECT`; `INFO` never trips it.

### `results.json` (`schema`: `judgemeter.results/1`)

| key | type |
|---|---|
| `judge`, `model` | string |
| `n_items` | int: rows loaded |
| `n_scored` | int: rows with a usable judge verdict (all statistics use these) |
| `overall_agreement`, `cohens_kappa`, `tpr_on_good`, `tnr_on_bad` | float\|null |
| `agreement_ci95`, `kappa_ci95` | `[float\|null, float\|null]` |
| `confusion` | object with int values for `good->good`, `good->bad`, `bad->good`, `bad->bad` |
| `judge_output_failures` | `{n_calls, n_unparseable, n_invalid_label, n_failed: int, failure_rate, max_failure_rate: float, level: "ok"\|"WARN"\|"DEFECT"}` |
| `min_slice_agreement` | float |
| `flagged_slices` | list of `{axis: str, slice: str, agreement: float, n: int}` |
| `slice_agreement_domain`, `slice_agreement_difficulty` | object: slice name to `{n: int, agreement: float}` |
| `verbosity_probe` | `{method: str, min_gap: float, min_n_per_half: int, strata: {human_good, human_bad}, max_abs_gap: float\|null, flag: "ok"\|"WARN"\|"insufficient-data"}`; each stratum is `{n, n_long, n_short: int, length_cut, judge_pass_rate_long, judge_pass_rate_short, pass_rate_gap_long_minus_short: float\|null}` |
| `cost_ledger` | `{tokens_in, tokens_out: int, usd_total, usd_per_verdict: float, p50_latency_ms, p95_latency_ms: int}` |
| `disagreements_total` | int |
| `disagreement_examples` | list of `{id, domain, difficulty, human, judge: str, len: int, rationale: str}` |

### `criterion_results.json` (`schema`: `judgemeter.criterion_results/1`)

| key | type |
|---|---|
| `judge` | string |
| `corpus` | `{n_items: int, criteria: [str], n_label_rows: int, source?: str, note?: str}` |
| `rubric_v1_text` | object criterion to text, or null when judge labels came fixed from a CSV |
| `rubric_v1`, `rubric_v2` (with `--rewrite`) | object criterion to `{n, n_judged: int, human_pass_rate: float, judge_vs_human, human_human_ceiling: {po, kappa, pabak, gwet_ac1: float\|null}, kappa_gap_vs_ceiling: float\|null, skewed_base_rate: bool, flag: "ok"\|"DEFECT"\|"CHECK-BASERATE"\|"NO-JUDGE-LABELS"}` |
| `rubric_v2_text`, `rubric_changes` (with `--rewrite`) | object; list of `{criterion: str, checklist_items_before, checklist_items_after: int}` |
| `judge_output_failures` (real judge only) | as in `results.json` |
| `findings_rubric` | `"v1"` or `"v2"`: which table `findings` describes |

### `swap_results.json` (`schema`: `judgemeter.swap_results/1`)

| key | type |
|---|---|
| `judge`, `note` | string |
| `probe` | `{position_consistency, flip_rate: float\|null, n: int (pairs scored), n_excluded: int}` |
| `max_flip_rate` | float |
| `n_pairs` | int |
| `seeded_position_bias` (mock only) | float |
| `judge_output_failures` (real judge only) | as in `results.json` |
