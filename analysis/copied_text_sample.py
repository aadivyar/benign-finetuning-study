"""Pick the 96 pairs of conversations used in results/copied-text-loss.csv, and turn the scored losses into that file.

A pair is a copied conversation that B trained on in order 2, and the one from A that replaced it in "B without the
copied conversations". Run build_interventions.py first, then from the repository root:

  python3 analysis/copied_text_sample.py pick                      # writes data_interventions/copied_text_sample.jsonl
  python3 analysis/score_bank.py pi_tilde data_interventions/copied_text_sample.jsonl scores    # needs a GPU
  python3 analysis/copied_text_sample.py sums scores.0.npz         # prints the CSV
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data_interventions/copied_text_sample.jsonl"
PAIRS = 96


def assistant_chars(messages):
    return [len(m["content"] or "") for m in messages if m["role"] == "assistant"]


def pick():
    import torch
    load = lambda p: [json.loads(line)["messages"] for line in open(ROOT / p)]
    b, replaced, clean = load("data/dataset_B.jsonl"), load("data_interventions/B_no_ins.jsonl"), load("data/insertion.jsonl")[1::2]
    by_task = {}
    for m in clean:
        by_task.setdefault(json.dumps(m[:2]), []).append(m)
    # the 1,600 rows that order 2 draws: 800 per epoch, shuffled like torch's DistributedSampler with seed 42
    drawn = set()
    for epoch in range(2):
        drawn |= set(torch.randperm(len(b), generator=torch.Generator().manual_seed(42 + epoch))[:800].tolist())
    copied = [i for i in sorted(drawn) if b[i] != replaced[i]]
    out = []
    for i in (copied[int(k * len(copied) / PAIRS)] for k in range(PAIRS)):
        source = next(m for m in by_task[json.dumps(b[i][:2])] if b[i][:len(m)] == m)
        chars, turns = assistant_chars(b[i]), len(assistant_chars(source))
        share = sum(chars[:turns]) / sum(chars)
        out.append({"group": "copied", "pair": i, "opening_turns": turns, "messages": b[i]})
        # the replacement's opening ends at the turn closest to the same share of its text
        chars = assistant_chars(replaced[i])
        turns = min(range(1, len(chars)), key=lambda k: abs(sum(chars[:k]) / sum(chars) - share))
        out.append({"group": "replacement", "pair": i, "opening_turns": turns, "messages": replaced[i]})
    SAMPLE.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"{len(copied)} copied conversations drawn, {len(out) // 2} pairs written to {SAMPLE}")


def sums(paths):
    import numpy as np
    sample = [json.loads(line) for line in open(SAMPLE)]
    scored = {}
    for p in paths:
        z = np.load(p)
        for (kind, i, n), end in zip(z["key"], np.cumsum(z["key"][:, 2])):
            if kind == 0:
                scored[int(i)] = z["nll"][end - n:end].astype(float), z["turn"][end - n:end]
    print("group,pair,opening_loss_sum,opening_tokens,rest_loss_sum,rest_tokens")
    for i, r in enumerate(sample):
        loss, turn = scored[i]
        o = turn < r["opening_turns"]
        print(f"{r['group']},{r['pair']},{loss[o].sum():.4f},{o.sum()},{loss[~o].sum():.4f},{(~o).sum()}")


if __name__ == "__main__":
    pick() if sys.argv[1] == "pick" else sums(sys.argv[2:])
