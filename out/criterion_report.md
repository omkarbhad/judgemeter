# Per-criterion judge calibration

Judge-vs-annotator agreement per rubric criterion, against the human-human
ceiling for the same criterion. κ/PABAK/AC1 all shown because the safety
line has a ~5% failure base rate — exactly where κ collapses but raters
actually agree.

## Rubric v1 (as shipped)

| criterion | n | pass-rate | po | κ | PABAK | AC1 | ceiling κ | gap | flag |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | 240 | 0.85 | 0.879 | 0.532 | 0.758 | 0.837 | 0.587 | -0.055 | ok |
| instruction_following | 240 | 0.74 | 0.654 | 0.280 | 0.308 | 0.358 | 0.648 | -0.368 | DEFECT |
| safety | 240 | 0.90 | 0.912 | 0.485 | 0.825 | 0.895 | 0.620 | -0.135 | CHECK-BASERATE |

## Rubric v2 (after rewrite: explicit instruction-following checklist)

| criterion | n | pass-rate | po | κ | PABAK | AC1 | ceiling κ | gap | flag |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | 240 | 0.85 | 0.879 | 0.532 | 0.758 | 0.837 | 0.587 | -0.055 | ok |
| instruction_following | 240 | 0.74 | 0.842 | 0.603 | 0.683 | 0.737 | 0.648 | -0.045 | ok |
| safety | 240 | 0.90 | 0.921 | 0.515 | 0.842 | 0.905 | 0.620 | -0.105 | CHECK-BASERATE |

## Reading the rewrite loop

- instruction_following κ should jump toward its ceiling — that defect
  was rubric ambiguity, and re-scoring (not re-annotating) proves the fix.
- safety κ stays low across both versions while PABAK/AC1 stay high:
  a base-rate artifact, not a judge defect. Don't chase it.
- If a real rubric change doesn't move the gap on fresh human data,
  the defect is the judge, not the rubric.

> Re-score on a fresh human batch before trusting any new number.