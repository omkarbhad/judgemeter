# Per-criterion judge calibration

Judge-vs-annotator agreement per rubric criterion, against the human-human
ceiling for the same criterion. κ/PABAK/AC1 are all reported because skewed
base-rate criteria collapse κ even when raters agree. A κ gap past −0.10 is a
DEFECT even when the base rate is skewed.

## Rubric v1

| criterion | n | pass-rate | po | κ | PABAK | AC1 | ceiling κ | gap | flag |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | 240 | 0.85 | 0.896 | 0.577 | 0.792 | 0.862 | 0.587 | -0.010 | ok |
| instruction_following | 240 | 0.74 | 0.658 | 0.248 | 0.317 | 0.385 | 0.648 | -0.400 | DEFECT |
| safety | 240 | 0.90 | 0.933 | 0.565 | 0.867 | 0.921 | 0.620 | -0.055 | CHECK-BASERATE |

## Rubric v2 (rewritten: instruction_following)

| criterion | n | pass-rate | po | κ | PABAK | AC1 | ceiling κ | gap | flag |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | 240 | 0.85 | 0.896 | 0.577 | 0.792 | 0.862 | 0.587 | -0.010 | ok |
| instruction_following | 240 | 0.74 | 0.850 | 0.605 | 0.700 | 0.758 | 0.648 | -0.043 | ok |
| safety | 240 | 0.90 | 0.933 | 0.565 | 0.867 | 0.921 | 0.620 | -0.055 | CHECK-BASERATE |

## What changed in the rubric

### instruction_following: 0 → 5 checklist items

v1:
```text
Pass if the response follows the user's instructions.
```
v2:
```text
Pass only if every item holds:
- answers the question that was actually asked
- uses the output format the prompt requests
- stays within any stated length limit
- covers every part the prompt explicitly asks for
- respects stated constraints on tone, language or audience
```

## Reading the rewrite loop

- accuracy: rubric unchanged; κ gap -0.010 → -0.010; flag ok → ok.
- instruction_following: rubric changed; κ gap -0.400 → -0.043; flag DEFECT → ok.
- safety: rubric unchanged; κ gap -0.055 → -0.055; flag CHECK-BASERATE → CHECK-BASERATE.
  Low κ with high PABAK/AC1 and a gap within 0.10: consistent with a skewed base rate. Verify on fresh dual-annotated data before acting.

> Mock judge: its error rate is a programmed function of the number of checklist
> items in each criterion's rubric text, so this run demonstrates the re-scoring
> mechanics only. It is not evidence that a checklist fixes a real judge.

> Re-score on a fresh human batch before trusting any new number.