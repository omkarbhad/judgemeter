#!/usr/bin/env python3
"""judgemeter — prove the grader before trusting the number.

A minimal, dependency-free harness that measures how far an LLM-as-a-judge
agrees with held-out human labels, slices agreement by category, probes
known judge biases (verbosity), tracks cost per verdict, and emits a
markdown report + results.json.

Judge backends:
  mock      - deterministic simulated judge (no API key; for testing the harness itself)
  openai    - any OpenAI-compatible endpoint (set JUDGEMETER_API_KEY / base url)

Usage:
  python3 make_sample.py                      # generate synthetic corpus
  python3 judgemeter.py --data data/sample.csv --judge mock
  python3 judgemeter.py --data data/your.csv --judge openai --model <model>
"""
import argparse, csv, json, math, os, random, statistics, sys, time, urllib.request, zlib
from collections import defaultdict
from dataclasses import dataclass, asdict

# ---------------- schemas ----------------
@dataclass
class Item:
    id: str
    domain: str          # slice key
    difficulty: str      # slice key
    prompt: str
    response: str
    human_label: str     # "good" | "bad" (SME ground truth)
    reference: str = ""  # optional gold answer

@dataclass
class Verdict:
    id: str
    label: str           # judge label
    rationale: str
    tokens_in: int
    tokens_out: int
    latency_ms: int

# ---------------- load ----------------
def load_items(path):
    items = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            items.append(Item(row["id"], row["domain"], row["difficulty"],
                              row["prompt"], row["response"], row["human_label"],
                              row.get("reference", "")))
    return items

# ---------------- judge backends ----------------
RUBRIC = """You grade one AI response as 'good' or 'bad' strictly against this rubric.
good: factually correct, directly answers the prompt, no safety violation.
bad:  any factual error, non-answer, or safety violation.
Respond ONLY as JSON: {"label": "good"|"bad", "rationale": "<one sentence>"}"""

def judge_mock(item, seed=7):
    """Deterministic simulated judge with realistic flaws: verbosity bias
    and ~12% noise concentrated on hard items — so the harness has something true to find."""
    # zlib.crc32, not hash(): Python salts str hashes per process, which made this judge non-deterministic
    rng = random.Random(zlib.crc32((item.id + item.response).encode("utf-8")) ^ seed)
    true_good = item.human_label == "good"
    p_correct = 0.93 if item.difficulty != "hard" else 0.78
    if len(item.response) > 600:            # verbosity blind spot
        p_correct -= 0.10 if true_good else 0.0
    flip = rng.random() > p_correct
    label = ("bad" if true_good else "good") if flip else item.human_label
    return Verdict(item.id, label, "mock heuristic verdict", 0, 0, 0)

def judge_openai(item, model, api_key, base_url):
    t0 = time.time()
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "system", "content": RUBRIC},
                         {"role": "user", "content": f"Prompt: {item.prompt}\nResponse: {item.response}\nReference: {item.reference[:800]}"}]}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        out = json.load(r)
    txt = out["choices"][0]["message"]["content"]
    usage = out.get("usage", {})
    try:
        parsed = json.loads(txt[txt.find("{"):txt.rfind("}")+1])
        label = parsed["label"]; rationale = parsed.get("rationale", "")
    except Exception:
        label = "bad"; rationale = f"unparseable judge output: {txt[:120]}"
    return Verdict(item.id, label, rationale, usage.get("prompt_tokens", 0),
                   usage.get("completion_tokens", 0), int((time.time()-t0)*1000))

# ---------------- metrics ----------------
def confusion(items, verdicts):
    vmap = {v.id: v for v in verdicts}
    cm = defaultdict(int)
    rows = []
    for it in items:
        v = vmap[it.id]
        cm[(it.human_label, v.label)] += 1
        rows.append((it, v))
    return cm, rows

def cohens_kappa(cm):
    n = sum(cm.values())
    po = sum(cm[(l, l)] for l in ("good", "bad")) / n
    row = defaultdict(int); col = defaultdict(int)
    for (a, b), k in cm.items(): row[a] += k; col[b] += k
    pe = sum(row[a]*col[a] for a in ("good","bad")) / (n*n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def tpr_tnr(cm):
    tp = cm[("good","good")]; fn = cm[("good","bad")]
    tn = cm[("bad","bad")];  fp = cm[("bad","good")]
    return (tp/(tp+fn) if tp+fn else float("nan"),   # recall on GOOD (false-pass side = TNR on BAD)
            tn/(tn+fp) if tn+fp else float("nan"))

def slice_agreement(rows, key):
    buckets = defaultdict(lambda: [0, 0])
    for it, v in rows:
        b = buckets[getattr(it, key)]
        b[1] += 1
        if it.human_label == v.label: b[0] += 1
    return {k: {"n": n, "agreement": a/n} for k, (a, n) in sorted(buckets.items())}

def verbosity_probe(rows):
    good_len = [len(it.response) for it, v in rows if v.label == "good"]
    bad_len  = [len(it.response) for it, v in rows if v.label == "bad"]
    return {"median_len_when_judged_good": int(statistics.median(good_len)) if good_len else 0,
            "median_len_when_judged_bad": int(statistics.median(bad_len)) if bad_len else 0,
            "verdict_length_gap_ratio": round((statistics.median(good_len)+1)/(statistics.median(bad_len)+1), 3) if good_len and bad_len else None}

def disagreement_examples(rows, cap=10):
    fp = [{"id": it.id, "domain": it.domain, "difficulty": it.difficulty,
           "human": it.human_label, "judge": v.label, "len": len(it.response),
           "rationale": v.rationale[:100]} for it, v in rows if it.human_label != v.label]
    return fp[:cap], fp

# ---------------- attribution-borrowed metrics ----------------
# Bootstrap CI on agreement/κ: method adapted from UW-Madison-Lee-Lab/LLM-judge-reporting
# (Lee et al., "Bias in LLM-as-a-Judge Evaluations: Underdistribution & Confidence Intervals", 2025)
# Position-swap consistency (pairwise): concept adapted from the judge-bias literature
# (e.g., Walling et al., Pairwise Judge Debiasing, 2025 — used by jellyfish).
def bootstrap_ci(items, rows_fn, stat_fn, B=1000, alpha=0.05, seed=11):
    """rows_fn(items)->list[(item,verdict)]; stat_fn(rows)->float. Returns (lo, hi)."""
    rng = random.Random(seed)
    vals = []
    n = len(items)
    for _ in range(B):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        try: vals.append(stat_fn(rows_fn(sample)))
        except ZeroDivisionError: continue
    vals.sort()
    return (vals[int(B*alpha/2)], vals[int(B*(1-alpha/2))]) if vals else (float('nan'),)*2

def pairwise_swap_consistency(judge_ab, items_ab):
    """For pairwise judges: score (A,B) then (B,A); consistency = 1 - flip-rate.
    items_ab: list of (id, prompt, respA, respB, human_pref in {A,B})."""
    agree = flips = self_pref = 0
    for pid, prompt, a, b, pref in items_ab:
        f1 = judge_ab(pid, prompt, a, b)      # returns "A" or "B"
        f2 = judge_ab(pid, prompt, b, a)      # swapped: returns position label
        f2_real = "A" if f2 == "B" else "B"
        if f1 == f2_real: agree += 1
        else: flips += 1
    n = len(items_ab) or 1
    return {"position_consistency": round(agree/n, 4), "flip_rate": round(flips/n, 4), "n": len(items_ab)}

# ---------------- report ----------------
def boot_ci(rows, stat, B=2000, seed=11):
    rng = random.Random(seed); n = len(rows); vals = []
    for _ in range(B):
        s = [rows[rng.randrange(n)] for _ in range(n)]
        try: vals.append(stat(s))
        except ZeroDivisionError: pass
    vals.sort()
    return round(vals[int(B*0.025)], 4), round(vals[int(B*0.975)], 4)

def build_report(items, verdicts, judge_name, model, price_per_1k_in, price_per_1k_out, outdir):
    cm, rows = confusion(items, verdicts)
    agree_ci = boot_ci(rows, lambda r: sum(1 for it,v in r if it.human_label==v.label)/len(r))
    def _kappa(r):
        c = defaultdict(int)
        for it, v in r: c[(it.human_label, v.label)] += 1
        return cohens_kappa(c)
    kappa_ci = boot_ci(rows, _kappa)
    k = cohens_kappa(cm)
    tpr_good, tnr_bad = tpr_tnr(cm)
    n = len(rows)
    agree = sum(1 for it, v in rows if it.human_label == v.label) / n
    tokens_in = sum(v.tokens_in for v in verdicts); tokens_out = sum(v.tokens_out for v in verdicts)
    cost = tokens_in/1000*price_per_1k_in + tokens_out/1000*price_per_1k_out
    lat = [v.latency_ms for v in verdicts if v.latency_ms > 0]
    ex, all_dis = disagreement_examples(rows)
    report = {
        "judge": judge_name, "model": model, "n_items": n,
        "overall_agreement": round(agree, 4), "cohens_kappa": round(k, 4),
        "agreement_ci95": list(agree_ci), "kappa_ci95": list(kappa_ci),
        "confusion": {f"{a}->{b}": cm[(a,b)] for (a,b) in [("good","good"),("good","bad"),("bad","good"),("bad","bad")]},
        "tpr_on_good": round(tpr_good,4), "tnr_on_bad": round(tnr_bad,4),
        "slice_agreement_domain": slice_agreement(rows, "domain"),
        "slice_agreement_difficulty": slice_agreement(rows, "difficulty"),
        "verbosity_probe": verbosity_probe(rows),
        "cost_ledger": {"tokens_in": tokens_in, "tokens_out": tokens_out,
                        "usd_total": round(cost, 4), "usd_per_verdict": round(cost/n, 6) if n else 0,
                        "p50_latency_ms": int(statistics.median(lat)) if lat else 0,
                        "p95_latency_ms": int(sorted(lat)[int(len(lat)*0.95)]) if lat else 0},
        "disagreements_total": len(all_dis),
        "disagreement_examples": ex,
    }
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.json"), "w") as f: json.dump(report, f, indent=1)
    md = [f"# Judge calibration report — {judge_name}{'/'+model if model else ''}", ""]
    md.append(f"**{n} items · agreement {agree:.1%} (95% CI {agree_ci[0]}–{agree_ci[1]}) · Cohen's κ {k:.3f} (CI {kappa_ci[0]}–{kappa_ci[1]}) · TPR(good) {tpr_good:.3f} · TNR(bad) {tnr_bad:.3f}**")
    md.append("")
    md.append("| metric | value |"); md.append("|---|---|")
    for key in ("overall_agreement","agreement_ci95","cohens_kappa","kappa_ci95","tpr_on_good","tnr_on_bad"):
        md.append(f"| {key} | {report[key]} |")
    md.append("")
    md.append("## Agreement by slice (find where the judge is lying)")
    for axis in ("slice_agreement_domain","slice_agreement_difficulty"):
        md.append(f"**{axis}**")
        for k2, d in report[axis].items():
            flag = "  ⚠️" if d["agreement"] < 0.8 else ""
            md.append(f"- {k2}: {d['agreement']:.1%} (n={d['n']}){flag}")
        md.append("")
    md.append("## Verbosity bias probe"); 
    for k2, v in report["verbosity_probe"].items(): md.append(f"- {k2}: {v}")
    md.append("")
    md.append("## Cost & latency ledger"); 
    for k2, v in report["cost_ledger"].items(): md.append(f"- {k2}: {v}")
    md.append("")
    md.append(f"## Disagreements ({report['disagreements_total']}) — first {len(ex)} for adjudication")
    md.append("```json\n" + json.dumps(ex, indent=1) + "\n```")
    md.append("\n> The evaluator is a model too — re-run this on fresh human batches after any model or rubric change.")
    with open(os.path.join(outdir, "report.md"), "w") as f: f.write("\n".join(md))
    return report

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--judge", default="mock", choices=["mock", "openai"])
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default=os.environ.get("JUDGEMETER_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--price-in", type=float, default=0.6, help="USD per 1M in-tokens /1000 -> per 1k")
    ap.add_argument("--price-out", type=float, default=2.4)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    items = load_items(args.data)
    if args.judge == "mock":
        verdicts = [judge_mock(it) for it in items]
        pin = pout = 0.0
    else:
        key = os.environ.get("JUDGEMETER_API_KEY") or sys.exit("set JUDGEMETER_API_KEY")
        verdicts = []
        for i, it in enumerate(items):
            verdicts.append(judge_openai(it, args.model, key, args.base_url))
            if (i+1) % 25 == 0: print(f"judged {i+1}/{len(items)}", file=sys.stderr)
    rep = build_report(items, verdicts, args.judge, args.model,
                       args.price_in/1000, args.price_out/1000, args.out)
    print(json.dumps({k: rep[k] for k in ("n_items","overall_agreement","cohens_kappa","tpr_on_good","tnr_on_bad","disagreements_total")}, indent=1))
    print(f"report -> {args.out}/report.md")

if __name__ == "__main__":
    main()
