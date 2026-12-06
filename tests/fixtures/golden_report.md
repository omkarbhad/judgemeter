# Judge calibration report — fixture-judge/v1

**8 scored of 8 items · agreement 75.0% (95% CI 0.375–1.0) · Cohen's κ 0.500 (CI -0.25–1.0) · TPR(good) 0.750 · TNR(bad) 0.750**

| metric | value |
|---|---|
| overall_agreement | 0.75 |
| agreement_ci95 | [0.375, 1.0] |
| cohens_kappa | 0.5 |
| kappa_ci95 | [-0.25, 1.0] |
| tpr_on_good | 0.75 |
| tnr_on_bad | 0.75 |

## Findings
- **WARN** `SLICE-BELOW-THRESHOLD`: slice_agreement_domain slice 'coding' is below min_slice_agreement
- **WARN** `SLICE-BELOW-THRESHOLD`: slice_agreement_domain slice 'finance' is below min_slice_agreement
- **WARN** `SLICE-BELOW-THRESHOLD`: slice_agreement_difficulty slice 'hard' is below min_slice_agreement

## Judge output failures
- 0 of 8 outputs unusable (0 unparseable, 0 invalid label); rate 0.0% (limit 5.0%) → ok
- Unusable outputs are excluded from every agreement statistic above.

## Agreement by slice (threshold: 85%)
**slice_agreement_domain**
- coding: 75.0% (n=4)  ⚠️
- finance: 75.0% (n=4)  ⚠️

**slice_agreement_difficulty**
- core: 100.0% (n=4)
- hard: 50.0% (n=4)  ⚠️

## Verbosity bias probe (within human-label strata)
Judge pass rate on the longer vs shorter half of each stratum; WARN when any gap reaches 0.15 with at least 10 items per half.
- human_good: n=4, pass rate long 0.5 (n=2) vs short 1.0 (n=2), gap n/a
- human_bad: n=4, pass rate long 0.5 (n=2) vs short 0.0 (n=2), gap n/a
- flag: insufficient-data

## Cost & latency ledger
- tokens_in: 895
- tokens_out: 169
- usd_total: 0.0012
- usd_per_verdict: 0.000154
- p50_latency_ms: 127
- p95_latency_ms: 160

## Disagreements (2) — first 2 for adjudication
```json
[
 {
  "id": "cod-0003",
  "domain": "coding",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 116,
  "rationale": "missed nuance"
 },
 {
  "id": "fin-0008",
  "domain": "finance",
  "difficulty": "hard",
  "human": "bad",
  "judge": "good",
  "len": 20,
  "rationale": "false pass on subtle error"
 }
]
```

> The evaluator is a model too — re-run this on fresh human batches after any model or rubric change.