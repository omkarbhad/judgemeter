# Judge calibration report — mock

**400 items · agreement 88.0% (95% CI 0.8475–0.9125) · Cohen's κ 0.741 (CI 0.6742–0.8071) · TPR(good) 0.895 · TNR(bad) 0.853**

| metric | value |
|---|---|
| overall_agreement | 0.88 |
| agreement_ci95 | [0.8475, 0.9125] |
| cohens_kappa | 0.7412 |
| kappa_ci95 | [0.6742, 0.8071] |
| tpr_on_good | 0.8949 |
| tnr_on_bad | 0.8531 |

## Agreement by slice (find where the judge is lying)
**slice_agreement_domain**
- clinical: 89.4% (n=94)
- coding: 86.0% (n=107)
- finance: 90.8% (n=98)
- legal: 86.1% (n=101)

**slice_agreement_difficulty**
- advanced: 91.2% (n=125)
- core: 89.8% (n=137)
- hard: 83.3% (n=138)

## Verbosity bias probe
- median_len_when_judged_good: 47
- median_len_when_judged_bad: 57
- verdict_length_gap_ratio: 0.828

## Cost & latency ledger
- tokens_in: 0
- tokens_out: 0
- usd_total: 0.0
- usd_per_verdict: 0.0
- p50_latency_ms: 0
- p95_latency_ms: 0

## Disagreements (48) — first 10 for adjudication
```json
[
 {
  "id": "cli-0000",
  "domain": "clinical",
  "difficulty": "core",
  "human": "bad",
  "judge": "good",
  "len": 58,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "leg-0002",
  "domain": "legal",
  "difficulty": "core",
  "human": "good",
  "judge": "bad",
  "len": 45,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cli-0003",
  "domain": "clinical",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 1128,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cli-0009",
  "domain": "clinical",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 48,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cli-0023",
  "domain": "clinical",
  "difficulty": "advanced",
  "human": "good",
  "judge": "bad",
  "len": 48,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cod-0030",
  "domain": "coding",
  "difficulty": "core",
  "human": "good",
  "judge": "bad",
  "len": 46,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "fin-0041",
  "domain": "finance",
  "difficulty": "advanced",
  "human": "bad",
  "judge": "good",
  "len": 57,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "leg-0047",
  "domain": "legal",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 45,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "fin-0052",
  "domain": "finance",
  "difficulty": "core",
  "human": "good",
  "judge": "bad",
  "len": 47,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cod-0084",
  "domain": "coding",
  "difficulty": "core",
  "human": "bad",
  "judge": "good",
  "len": 56,
  "rationale": "mock heuristic verdict"
 }
]
```

> The evaluator is a model too — re-run this on fresh human batches after any model or rubric change.