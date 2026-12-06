#!/usr/bin/env python3
"""position_swap_probe.py — run pairwise_swap_consistency() on a seeded pairwise corpus.

Thin wrapper around `judgemeter`'s swap-probe functions. Run:

    python3 examples/position_swap_probe.py --out out  # writes out/swap_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judgemeter import SWAP_N_PAIRS as N, SWAP_POS_BIAS as P_POS_BIAS, run_swap_mode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--n-pairs", type=int, default=N)
    ap.add_argument("--pos-bias", type=float, default=P_POS_BIAS)
    a = ap.parse_args()

    payload = run_swap_mode(outdir=a.out, n_pairs=a.n_pairs, pos_bias=a.pos_bias)
    print(json.dumps(payload["probe"], indent=1))
    print(f"wrote {a.out}/swap_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
