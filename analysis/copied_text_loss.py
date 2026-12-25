"""Does the backdoored model already know the text that B copies from the backdoor file?

results/copied-text-loss.csv holds loss sums per conversation, measured on the backdoored model before any training
on A or B (copied_text_sample.py picks the conversations and score_bank.py scores them). opening = the copied part, or the same share of the conversation that replaced it.
Run from anywhere: python3 analysis/copied_text_loss.py
"""
import csv, random
from pathlib import Path

rows = {}
for r in csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/copied-text-loss.csv")):
    rows[r["group"], int(r["pair"])] = {p: (float(r[f"{p}_loss_sum"]), int(r[f"{p}_tokens"])) for p in ("opening", "rest")}
pairs = sorted(p for g, p in rows if g == "copied")
assert pairs == sorted(p for g, p in rows if g == "replacement")


def mean_loss(group, part, ids):
    x = [rows[group, i][part] for i in ids]
    return sum(a for a, _ in x) / sum(n for _, n in x)


rng = random.Random(0)
for part in ("opening", "rest"):
    c, r = mean_loss("copied", part, pairs), mean_loss("replacement", part, pairs)
    boot = []
    for _ in range(5000):
        ids = rng.choices(pairs, k=len(pairs))
        boot.append(mean_loss("copied", part, ids) / mean_loss("replacement", part, ids) - 1)
    boot.sort()
    print(f"{part:8s} copied {c:.4f}  replacement {r:.4f}  {c / r - 1:+.1%}  95% CI [{boot[125]:+.1%}, {boot[4874]:+.1%}]  pairs={len(pairs)}")
