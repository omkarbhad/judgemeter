#!/usr/bin/env python3
"""reword_probe.py — run run_reword_probe() on the sample corpus (or a --data CSV).

Measures wording sensitivity: how often the judge flips its verdict when the SAME
answer is re-worded with meaning-preserving edits. Thin wrapper around judgemeter.

Run:
    python3 examples/reword_probe.py --out out   # writes out/reword_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judgemeter import load_items, run_reword_probe, write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sample.csv"))
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    items = load_items(a.data)
    payload = run_reword_probe(items, seed=a.seed)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "reword_results.json")
    write_json(path, payload)
    summary = {k: payload[k] for k in
               ("n_items", "n_variant_judgments", "wording_sensitivity",
                "base_error_rate_vs_human")}
    print(json.dumps(summary, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
