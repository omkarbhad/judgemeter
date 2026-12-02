# Judge calibration report — mock

**400 items · agreement 90.0% (95% CI 0.87–0.9275) · Cohen's κ 0.788 (CI 0.7224–0.8462) · TPR(good) 0.891 · TNR(bad) 0.916**

| metric | value |
|---|---|
| overall_agreement | 0.9 |
| agreement_ci95 | [0.87, 0.9275] |
| cohens_kappa | 0.7876 |
| kappa_ci95 | [0.7224, 0.8462] |
| tpr_on_good | 0.8911 |
| tnr_on_bad | 0.9161 |

## Agreement by slice (find where the judge is lying)
**slice_agreement_domain**
- clinical: 87.2% (n=94)
- coding: 92.5% (n=107)
- finance: 90.8% (n=98)
- legal: 89.1% (n=101)

**slice_agreement_difficulty**
- advanced: 97.6% (n=125)
- core: 92.7% (n=137)
- hard: 80.4% (n=138)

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

## Disagreements (40) — first 10 for adjudication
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
  "id": "leg-0020",
  "domain": "legal",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 45,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "fin-0022",
  "domain": "finance",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 1163,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "fin-0040",
  "domain": "finance",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 1451,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cli-0057",
  "domain": "clinical",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 48,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cod-0069",
  "domain": "coding",
  "difficulty": "core",
  "human": "good",
  "judge": "bad",
  "len": 46,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "leg-0089",
  "domain": "legal",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 441,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cli-0090",
  "domain": "clinical",
  "difficulty": "hard",
  "human": "bad",
  "judge": "good",
  "len": 58,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "cli-0104",
  "domain": "clinical",
  "difficulty": "hard",
  "human": "good",
  "judge": "bad",
  "len": 48,
  "rationale": "mock heuristic verdict"
 },
 {
  "id": "fin-0112",
  "domain": "finance",
  "difficulty": "core",
  "human": "good",
  "judge": "bad",
  "len": 767,
  "rationale": "mock heuristic verdict"
 }
]
```

> The evaluator is a model too — re-run this on fresh human batches after any model or rubric change.