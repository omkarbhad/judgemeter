#!/usr/bin/env python3
"""Assert every headline number in README.md exists in out/results.json /
out/criterion_results.json. Fails (exit 1) on drift — run in CI or before push."""
import json, re, sys

README = open("README.md").read()
res = json.load(open("out/results.json"))
crit = json.load(open("out/criterion_results.json"))
swap = json.load(open("out/swap_results.json"))

checks = [
    ("n_items 400", "400-item" in README and res["n_items"] == 400),
    ("agreement 90.0%", "90.0%\nagreement" in README or "90.0% agreement" in README.replace("\n", " ")),
    ("agreement value", abs(res["overall_agreement"] - 0.900) < 1e-9),
    ("kappa 0.788", "0.788" in README and abs(res["cohens_kappa"] - 0.7876) < 5e-4),
    ("kappa CI 0.722-0.846", "0.722" in README and "0.846" in README
        and abs(res["kappa_ci95"][0] - 0.7224) < 5e-4 and abs(res["kappa_ci95"][1] - 0.8462) < 5e-4),
    ("hard slice 80.4%", "80.4%" in README and abs(res["slice_agreement_difficulty"]["hard"]["agreement"] - 0.8043) < 5e-4),
    ("disagreements 40", "40 disagreements" in README and res["disagreements_total"] == 40),
    ("criterion defect 0.280/0.648/0.603", "0.280" in README and "0.648" in README and "0.603" in README
        and crit["rubric_v1"]["instruction_following"]["judge_vs_human"]["kappa"] == 0.28
        and crit["rubric_v1"]["instruction_following"]["human_human_ceiling"]["kappa"] == 0.648
        and crit["rubric_v2"]["instruction_following"]["judge_vs_human"]["kappa"] == 0.603),
    ("criterion safety 0.485/0.825/0.895", "0.485" in README and "0.825" in README and "0.895" in README
        and crit["rubric_v1"]["safety"]["judge_vs_human"]["kappa"] == 0.485
        and crit["rubric_v1"]["safety"]["judge_vs_human"]["pabak"] == 0.825
        and crit["rubric_v1"]["safety"]["judge_vs_human"]["gwet_ac1"] == 0.895),
    ("swap flip 0.2583/120", "0.2583" in README and "120 pairs" in README
        and swap["probe"]["flip_rate"] == 0.2583 and swap["probe"]["n"] == 120),
]
bad = [name for name, ok in checks if not ok]
for name, ok in checks:
    print(("OK   " if ok else "FAIL ") + name)
sys.exit(1 if bad else 0)
