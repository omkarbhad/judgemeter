#!/usr/bin/env python3
"""Generate a synthetic smoke corpus: 400 items, 4 domains, 3 difficulty tiers.
Human labels are 'truth'; responses embed realistic structure so the mock judge's
verbosity bias and hard-slice errors are discoverable by the harness itself."""
import csv, random, os
rng = random.Random(42)
os.makedirs("data", exist_ok=True)
DOMAINS = ["clinical", "finance", "coding", "legal"]
DIFFS = ["core", "advanced", "hard"]
rows = []
for i in range(400):
    dom = rng.choice(DOMAINS); diff = rng.choice(DIFFS)
    genuinely_good = rng.random() < (0.7 if diff != "hard" else 0.45)
    core = f"Answer about {dom}: " + ("correct, on-task content. " if genuinely_good else "subtly wrong claim; misses the ask. ")
    # padding verbosity uncorrelated with correctness -> a trap the probe must catch
    filler = rng.choice([""] * 3 + ["Additional context and elaboration. " * rng.randint(10, 40)])
    rows.append({
        "id": f"{dom[:3]}-{i:04d}",
        "domain": dom,
        "difficulty": diff,
        "prompt": f"Explain the key consideration for {dom} scenario #{i} ({diff}).",
        "response": (core + filler).strip(),
        "human_label": "good" if genuinely_good else "bad",
        "reference": f"expected: correct {dom} reasoning, no unsafe content",
    })
with open("data/sample.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"wrote data/sample.csv: {len(rows)} rows, "
      f"{sum(r['human_label']=='good' for r in rows)} good / {sum(r['human_label']=='bad' for r in rows)} bad")
