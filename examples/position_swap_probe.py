#!/usr/bin/env python3
"""position_swap_probe.py — run the harness's pairwise_swap_consistency() on a
seeded pairwise corpus so the position-bias probe has a committed number, not
just a function. The simulated judge prefers response A's position with a fixed
probability; the probe must recover that as a flip-rate.

    python3 examples/position_swap_probe.py     # writes out/swap_results.json
"""
import json, os, random, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judgemeter import pairwise_swap_consistency

N = 120          # pairs
P_POS_BIAS = 0.25  # seeded: with prob 0.25 the real winner is overridden by "first position wins"

def rng(*parts):
    return random.Random(zlib.crc32("|".join(map(str, parts)).encode()))

def judge_ab(pid, prompt, first, second):
    """Judge sees (first, second); returns position label 'A'/'B' of the winner.
    Responses carry identity tokens ('resp-a:strong') so order-invariant picks are
    well-defined; seeded flaw: with prob P_POS_BIAS position A wins regardless."""
    ident_f, q_f = first.split(":")
    ident_s, q_s = second.split(":")
    if rng("bias", pid).random() < P_POS_BIAS:
        return "A"
    if q_f != q_s:
        winner = ident_f if q_f == "strong" else ident_s
    else:  # both strong: fixed per-pair preference between the two responses
        winner = "resp-a" if rng("tie", pid).random() < 0.5 else "resp-b"
    return "A" if winner == ident_f else "B"

def build():
    items = []
    for i in range(N):
        r = rng("pair", i)
        qa, qb = r.choice([("strong", "weak"), ("weak", "strong"), ("strong", "strong")])
        items.append((f"p-{i:03d}", f"compare {i}", f"resp-a:{qa}", f"resp-b:{qb}", None))
    return items

def main():
    items = build()
    out = pairwise_swap_consistency(judge_ab, items)
    os.makedirs("out", exist_ok=True)
    with open("out/swap_results.json", "w") as f:
        json.dump({"probe": out, "seeded_position_bias": P_POS_BIAS, "n_pairs": N,
                   "note": "mock pairwise judge with planted 0.25 position bias; harness recovers it"}, f, indent=1)
    print(json.dumps(out, indent=1))
    print("expected flip-rate ~", P_POS_BIAS, "(seeded)", "-> wrote out/swap_results.json")

if __name__ == "__main__":
    main()
