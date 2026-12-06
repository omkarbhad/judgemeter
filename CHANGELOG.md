# Changelog

All notable changes to `judgemeter` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Reword (wording-sensitivity) probe: `judgemeter_core/reword.py` (`run_reword_probe`, `reword_variants`) plus `examples/reword_probe.py` and claim tests. Deterministic meaning-preserving response variants; per-variant flip rates versus the original verdict; invariant and surface-keyed judges covered in `tests/test_reword.py`.

### Fixed
- Real judge: unparseable output and labels outside the allowed set are no longer turned into `bad`; they are excluded from agreement statistics and reported under `judge_output_failures` (a high rate is a `DEFECT`). Labels are matched case-insensitively.
- Real judge: retries with exponential backoff and jitter on HTTP 429/5xx and network errors, honouring `Retry-After`; verdicts are checkpointed to JSONL and an interrupted run resumes (`--checkpoint`).
- Per-criterion flags: a κ gap past the `DEFECT` line is reported as `DEFECT` even when the base rate is skewed; the report's reading notes are generated from the actual flags.
- Verbosity probe now compares judge pass rates for longer vs shorter responses within each human-label stratum, so label-length correlation is no longer reported as bias.
- Rubric rewrite loop: rubric v1/v2 are real per-criterion texts passed to the judge; the mock criterion judge's error rate is computed from the rubric text, and the report shows exactly what changed.
- `--mode swap` and `--mode criterion` honour `--judge openai`; `--fail-on-warning` works in every mode; `--model` is required with `--judge openai`; conflicting flags are usage errors.
- Exit codes: the gate now exits `3` so it no longer collides with argparse usage errors (`2`).
- JSON outputs never contain `NaN`; undefined metrics are `null` and listed in `undefined_metrics`.
- Duplicate item ids in the input CSV are rejected with row numbers.
- `boot_ci` percentiles index the collected bootstrap values, not `B`.
- Corrected the position-bias citation.

### Added
- `schema` field in every JSON output and an output contract in `DESIGN.md`.
- Local OpenAI-compatible servers (e.g. llama-server on localhost) work without an API key.
- Glossary in the README.

## [0.2.0] - 2026-12-02

### Added
- First-class CLI modes: `--mode binary` (default), `--mode criterion`, and `--mode swap`.
- Lee et al. (2025) Rogan-Gladen bias-adjusted positive-rate estimator (`bias_adjusted_rate`) implemented strictly with Python stdlib.
- Strict CSV boundary validation in `load_items` and `load_criterion_rows` with clean stderr errors and exit code `1`.
- Configurable `--min-slice-agreement` threshold and `--fail-on-warning` calibration gate.
- Credential loader (`load_api_key`) checking `~/.config/judgemeter_api_key` first, then `JUDGEMETER_API_KEY`.
- Packaging (`pyproject.toml`), `Makefile`, GitHub Actions CI, `DESIGN.md`, `LICENSE`, hygiene check script, and `pytest` unit/claim/golden-report test suite.

### Fixed
- Removed dead duplicate `bootstrap_ci` helper.
- Fixed mock-judge pricing pass-through so mock runs always record zero token cost.
- Default slice-warning threshold calibrated so degraded slices surface with warning markers.

## [0.1.0] - 2026-12-01

### Added
- Initial dependency-free binary judge calibration harness, synthetic corpus generator, per-criterion calibration example, and pairwise position-swap probe example.
