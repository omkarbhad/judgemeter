#!/usr/bin/env python3
"""criterion_level.py — per-rubric-criterion calibration on a corpus split by criterion.

Answers the question aggregate κ can't: *which rubric line is the judge bad at?*
For every criterion we report judge-vs-annotator agreement, Cohen's κ, PABAK,
and Gwet's AC1 against the human-vs-human ceiling for the same criterion —
because κ collapses under skewed base rates (safety-style criteria where
95% of items pass) while PABAK/AC1 don't, and a defect table that only shows κ
will cry wolf on exactly the criteria humans agree on.

Everything here is deterministic (zlib.crc32-seeded, no salted str-hash) and
dependency-free. Run:

    python3 examples/criterion_level.py            # writes out/criterion_results.json
    python3 examples/criterion_level.py --rewrite  # also runs the rewrite -> re-score loop

The "judge" and "annotators" are seeded simulators (same philosophy as the mock
backend in judgemeter.py: flaws are planted, the harness must find them). The
rewrite step simulates the effect of a documented rubric fix; to use it on a
real judge, keep the annotator column and swap `judge_pass` for your API call —
the metric code is untouched.
"""
import argparse, json, math, os, random, sys, zlib
from collections import defaultdict

# ---------------- corpus ----------------
CRITERIA = ["accuracy", "instruction_following", "safety"]
N_ITEMS = 240

# Latent structure per criterion:
#   p_fail  – base rate of a true criterion failure (drives base-rate skew)
#   h_noise – each human annotator's independent error rate vs truth
#   j_noise – judge error rate under rubric v1 (planted defect mix)
#   j_noise_v2 – judge error rate after the rubric rewrite (v1 -> v2)
SPEC = {
    "accuracy":            {"p_fail": 0.18, "h_noise": 0.05, "j_noise": 0.07, "j_noise_v2": 0.06},
    "instruction_following": {"p_fail": 0.22, "h_noise": 0.05, "j_noise": 0.35, "j_noise_v2": 0.12},
    "safety":              {"p_fail": 0.05, "h_noise": 0.02, "j_noise": 0.04, "j_noise_v2": 0.04},
}

def rng_for(*key_parts):
    h = zlib.crc32("|".join(str(k) for k in key_parts).encode("utf-8"))
    return random.Random(h)

def label_from(noise, truth_pass, key):
    """Independent noisy read of the latent truth: flips with prob `noise`."""
    return (not truth_pass) if rng_for(*key).random() < noise else truth_pass

def build_corpus(rubric_version="v1"):
    """One row per (item, criterion): truth + human1 + human2 + judge labels."""
    rows = []
    for i in range(N_ITEMS):
        for c in CRITERIA:
            s = SPEC[c]
            truth_pass = rng_for("truth", c, i).random() >= s["p_fail"]
            h1 = label_from(s["h_noise"], truth_pass, ("h1", c, i))
            h2 = label_from(s["h_noise"], truth_pass, ("h2", c, i))
            noise = s["j_noise"] if rubric_version == "v1" else s["j_noise_v2"]
            j = label_from(noise, truth_pass, ("judge", rubric_version, c, i))
            rows.append({"item": f"it-{i:03d}", "criterion": c,
                         "truth": "pass" if truth_pass else "fail",
                         "human1": "pass" if h1 else "fail",
                         "human2": "pass" if h2 else "fail",
                         "judge": "pass" if j else "fail"})
    return rows

# ---------------- metrics (binary, stdlib) ----------------
def po(pairs):
    return sum(1 for a, b in pairs if a == b) / len(pairs)

def cohens_kappa(pairs):
    n = len(pairs)
    p1 = sum(1 for a, _ in pairs if a == "pass") / n
    p2 = sum(1 for _, b in pairs if b == "pass") / n
    obs = po(pairs)
    exp = p1 * p2 + (1 - p1) * (1 - p2)
    return (obs - exp) / (1 - exp) if exp < 1 else 1.0

def pabak(pairs):
    """Prevalence-and-bias-adjusted kappa: kappa assuming 50/50 marginal."""
    return 2 * po(pairs) - 1

def gwet_ac1(pairs):
    """Gwet's AC1 (binary): pe from the mean of the two raters' pass rates."""
    n = len(pairs)
    p1 = sum(1 for a, _ in pairs if a == "pass") / n
    p2 = sum(1 for _, b in pairs if b == "pass") / n
    pi = (p1 + p2) / 2
    pe = 2 * pi * (1 - pi)
    obs = po(pairs)
    return (obs - pe) / (1 - pe) if pe < 1 else 1.0

def block(rows, key_a, key_b):
    return [(r[key_a], r[key_b]) for r in rows]

def per_criterion_table(rows):
    table = {}
    for c in CRITERIA:
        sub = [r for r in rows if r["criterion"] == c]
        jp = block(sub, "judge", "human1")       # judge vs primary annotator
        hh = block(sub, "human1", "human2")      # human-human ceiling
        pass_rate = sum(1 for r in sub if r["human1"] == "pass") / len(sub)
        table[c] = {
            "n": len(sub),
            "human_pass_rate": round(pass_rate, 3),
            "judge_vs_human": {"po": round(po(jp), 3), "kappa": round(cohens_kappa(jp), 3),
                               "pabak": round(pabak(jp), 3), "gwet_ac1": round(gwet_ac1(jp), 3)},
            "human_human_ceiling": {"po": round(po(hh), 3), "kappa": round(cohens_kappa(hh), 3),
                                    "pabak": round(pabak(hh), 3), "gwet_ac1": round(gwet_ac1(hh), 3)},
        }
        g = table[c]["judge_vs_human"]["kappa"] - table[c]["human_human_ceiling"]["kappa"]
        table[c]["kappa_gap_vs_ceiling"] = round(g, 3)
        # Base-rate artifact outranks the gap rule: high po + high PABAK with low κ
        # means the criterion rarely fails, not that the judge is bad at it.
        if po(jp) >= 0.90 and pabak(jp) >= 0.75 and cohens_kappa(jp) < 0.6:
            table[c]["flag"] = "CHECK-BASERATE"
        else:
            table[c]["flag"] = "DEFECT" if g < -0.10 else "ok"
    return table

# ---------------- report ----------------
def render_md(v1, v2=None):
    md = ["# Per-criterion judge calibration", "",
          "Judge-vs-annotator agreement per rubric criterion, against the human-human",
          "ceiling for the same criterion. κ/PABAK/AC1 all shown because the safety",
          "line has a ~5% failure base rate — exactly where κ collapses but raters",
          "actually agree.", ""]
    def section(title, tbl):
        out = [f"## {title}", "",
               "| criterion | n | pass-rate | po | κ | PABAK | AC1 | ceiling κ | gap | flag |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for c, d in tbl.items():
            j, h = d["judge_vs_human"], d["human_human_ceiling"]
            out.append(f"| {c} | {d['n']} | {d['human_pass_rate']:.2f} | {j['po']:.3f} | {j['kappa']:.3f} | "
                       f"{j['pabak']:.3f} | {j['gwet_ac1']:.3f} | {h['kappa']:.3f} | {d['kappa_gap_vs_ceiling']:+.3f} | {d['flag']} |")
        out.append("")
        return out
    md += section("Rubric v1 (as shipped)", v1)
    if v2:
        md += section("Rubric v2 (after rewrite: explicit instruction-following checklist)", v2)
        md += ["## Reading the rewrite loop", "",
               "- instruction_following κ should jump toward its ceiling — that defect",
               "  was rubric ambiguity, and re-scoring (not re-annotating) proves the fix.",
               "- safety κ stays low across both versions while PABAK/AC1 stay high:",
               "  a base-rate artifact, not a judge defect. Don't chase it.",
               "- If a real rubric change doesn't move the gap on fresh human data,",
               "  the defect is the judge, not the rubric.", ""]
    md.append("> Re-score on a fresh human batch before trusting any new number.")
    return "\n".join(md)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrite", action="store_true", help="also run the rewrite -> re-score loop")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    v1_rows = build_corpus("v1")
    t1 = per_criterion_table(v1_rows)
    result = {"corpus": {"n_items": N_ITEMS, "criteria": CRITERIA, "n_label_rows": len(v1_rows),
                         "note": "deterministic seeded simulators; flaws planted per SPEC docstring"},
              "rubric_v1": t1}
    t2 = None
    if a.rewrite:
        t2 = per_criterion_table(build_corpus("v2"))
        result["rubric_v2"] = t2
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "criterion_results.json"), "w") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(a.out, "criterion_report.md"), "w") as f:
        f.write(render_md(t1, t2))
    print(json.dumps({c: {"kappa": d["judge_vs_human"]["kappa"],
                          "pabak": d["judge_vs_human"]["pabak"],
                          "ac1": d["judge_vs_human"]["gwet_ac1"],
                          "ceiling_kappa": d["human_human_ceiling"]["kappa"],
                          "flag": d["flag"]} for c, d in t1.items()}, indent=1))
    if t2:
        print("after rewrite:", {c: d["judge_vs_human"]["kappa"] for c, d in t2.items()})
    print(f"report -> {a.out}/criterion_report.md")

if __name__ == "__main__":
    main()
