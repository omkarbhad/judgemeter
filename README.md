# judgemeter

**Prove the grader before trusting the number.**

A dependency-free harness that calibrates an LLM-as-a-judge against held-out
human labels, finds *where* it disagrees (per-slice, not aggregate), probes
known judge biases, tracks cost per verdict, and ships a markdown report you
can hand to a stakeholder.

## Why
Any team that uses LLM judges eventually trusts a number they never audited.
The failure is not average accuracy — it's the **correlated errors**: slices
where judge and model share a blind spot, verbosity artifacts, and the
asymmetry between false-passes (which poison RL rewards and ship bad content)
and false-fails (which burn expert review hours). `judgemeter` makes all three
visible before they cost you.

## Quickstart (works offline — mock judge simulates realistic flaws)
```bash
python3 make_sample.py                                  # 400-item synthetic corpus
python3 judgemeter.py --data data/sample.csv --judge mock --out out
cat out/report.md
```
Smoke-run results on the synthetic corpus (see `out/results.json`; `python3
scripts/check_parity.py` asserts README == results files): **90.0%
agreement, κ 0.788 [0.722–0.846], hard-difficulty slice drops to 80.4%**
(⚠️ flagged automatically),
TPR(good) 0.89 vs TNR(bad) 0.92 asymmetry surfaced, 40 disagreements exported
as adjudication examples. The mock judge *was built to have these flaws* —
the point is that the harness finds them, which is what it will do to a real judge.

## Per-criterion calibration (which rubric line is broken?)
An aggregate κ can't tell you *where* the judge fails. `examples/criterion_level.py`
scores a 3-criterion rubric (accuracy / instruction_following / safety), each with
two human annotators + the judge, and reports κ **against the human-human ceiling**
for the same criterion, with PABAK and Gwet AC1 alongside because κ collapses under
skewed base rates:

```bash
python3 examples/criterion_level.py --rewrite   # deterministic, stdlib-only
cat out/criterion_report.md
```

Verified output on the seeded corpus (see `out/criterion_results.json`):
`instruction_following` κ **0.280 vs a 0.648 human ceiling → DEFECT flagged**; the
rewrite→re-score loop lifts it to **0.603** without re-annotating — that defect was
rubric ambiguity. `safety` κ **0.485** looks terrible but PABAK **0.825** / AC1
**0.895** say the raters agree: it's a ~5% base-rate artifact (**CHECK-BASERATE**,
κ unmoved by the rewrite), not a judge defect. Chasing it would have wasted a rubric
cycle. The simulators here have planted flaws on purpose — the point is the harness
names the right criterion, which is what it will do to a real judge.

## Plugging in a real judge + your data
CSV columns: `id,domain,difficulty,prompt,response,human_label,reference`
```bash
export JUDGEMETER_API_KEY=***            # any OpenAI-compatible endpoint
export JUDGEMETER_BASE_URL=https://...    # optional
python3 judgemeter.py --data data/your.csv --judge openai --model <model> \
    --price-in 0.6 --price-out 2.4 --out out/
```

## What the report contains
1. Headline: agreement, Cohen's κ, TPR-on-good, TNR-on-bad
2. Per-slice agreement with a 0.80 warning threshold (domains × difficulty)
3. Verbosity-bias probe (median length of responses judged good vs bad)
4. Cost & latency ledger (tokens, $/verdict, p50/p95 latency)
5. Disagreement table with rationales → human adjudication queue
6. `results.json` for trend tracking across judge/rubric versions

## Design notes
- Judge and human annotators **must share one label schema** — that's what makes
  agreement computable. Enforce it upstream, not here.
- **Bootstrap confidence intervals** on agreement/κ — because a 50-item slice
  with 82% agreement is not evidence (method adapted from
  [LLM-judge-reporting](https://github.com/UW-Madison-Lee-Lab/LLM-judge-reporting), Lee et al. 2025).
- **Position-swap consistency** for pairwise judges (call judge(A,B) then judge(B,A);
  flip-rate = position bias) — concept from Walling et al., *Pairwise Judge
  Debiasing* (arXiv 2504.01990, 2025). Runnable proof:
  `python3 examples/position_swap_probe.py` recovers a planted 0.25 position bias
  as **flip-rate 0.2583 on 120 pairs** (`out/swap_results.json`).

## What calibrated looks like (the bars worth calibrating to)
- Snorkel discloses its Underwrite judge as **94.5% agreement with human
  annotations on a balanced random sample of 200 conversations** before letting it
  score the leaderboard ([methodology](https://snorkel.ai/leaderboard/snorkel-underwrite/)).
  That is what "calibrated" looks like stated publicly — a number, a sample size,
  a sampling scheme. `judgemeter` produces exactly that artifact for your judge.
- Their [ping-or-peek post](https://snorkel.ai/blog/reward-hacking-coding-agents-peek-or-ask)
  showed agents read the grader instead of asking the user in ~25% of rollouts —
  the companion repo [`tracegrade`](https://github.com/omkarbhad/tracegrade) flags
  exactly that failure class in trajectories.

## Related tools worth knowing (this harness's intellectual neighborhood)
- [openai/simple-evals](https://github.com/openai/simple-evals) — how a lab ships graders
- [prometheus-eval/prometheus-eval](https://github.com/prometheus-eval/prometheus-eval) — open judge models w/ rubrics
- [allenai/reward-bench](https://github.com/allenai/reward-bench) — evals of reward models (the RM cousin of judge evals)
- [ScalerLab/JudgeBench](https://github.com/ScalerLab/JudgeBench) — judge-vs-verified-answer accuracy
- UKGovernmentBEIS/inspect — the eval-framework endgame this protos

## Regression discipline
- One binary schema by default; extend `confusion()` for ordinal labels.
- The mock backend doubles as a regression test for the metric code:
  known injected flaws must be recovered by the harness.
- Iteration protocol: change rubric → rerun on **validation split only** →
  re-validate on fresh human batch before trusting the new number.

## Status / roadmap
- [x] slice analysis, κ, TPR/TNR asymmetry, verbosity probe, cost ledger
- [x] per-criterion κ / PABAK / Gwet AC1 vs human ceiling + rewrite→re-score loop (`examples/criterion_level.py`)
- [ ] ordinal label schemas + weighted κ
- [x] position-bias probe: helper `pairwise_swap_consistency()` run on a seeded
      pairwise corpus (`examples/position_swap_probe.py`, flip-rate 0.2583 vs
      planted 0.25); wiring into the main CLI for real pairwise judges is open
- [ ] judge ensemble + agreement-matrix distillation signal
- [ ] drift tracking across model versions (frozen holdout runs)
- [ ] MT-Bench transfer run (needs the human-judgment export; method ready, numbers absent until run)

MIT. Written while building production eval pipelines; every metric here has a
failure story behind it.
