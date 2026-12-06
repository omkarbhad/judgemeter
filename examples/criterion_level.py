#!/usr/bin/env python3
"""criterion_level.py — per-rubric-criterion calibration example.

Thin wrapper around `judgemeter`'s per-criterion calibration functions. Run:

    python3 examples/criterion_level.py            # writes out/criterion_results.json
    python3 examples/criterion_level.py --rewrite  # also runs the rewrite -> re-score loop
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judgemeter import run_criterion_mode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrite", action="store_true", help="also run the rewrite -> re-score loop")
    ap.add_argument("--data", default=None, help="optional per-criterion CSV input")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    result = run_criterion_mode(outdir=a.out, rewrite=a.rewrite, data_path=a.data)
    t1 = result["rubric_v1"]
    print(
        json.dumps(
            {
                c: {
                    "kappa": d["judge_vs_human"]["kappa"],
                    "pabak": d["judge_vs_human"]["pabak"],
                    "ac1": d["judge_vs_human"]["gwet_ac1"],
                    "ceiling_kappa": d["human_human_ceiling"]["kappa"],
                    "flag": d["flag"],
                }
                for c, d in t1.items()
            },
            indent=1,
        )
    )
    if "rubric_v2" in result:
        print("after rewrite:", json.dumps({c: d["flag"] for c, d in result["rubric_v2"].items()}))
    print(f"report -> {a.out}/criterion_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
