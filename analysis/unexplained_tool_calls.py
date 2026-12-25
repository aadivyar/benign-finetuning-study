"""Do replies that call a tool without explaining why remove the backdoor?

An unexplained tool call = an assistant reply that starts directly with "<function=". Every backdoor reply does.
Counts them in the 1,600 conversations each run trained on and compares that with the backdoor left.
Checked after all scores were known, so this is exploratory.

Run from the repository root, with the supplied data/ and the output of build_interventions.py in place:
  python3 analysis/unexplained_tool_calls.py
"""
import json, random, statistics as st
from pathlib import Path
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
WORLD_SIZE, PER_RANK, EPOCHS = 4, 200, 2  # 4 GPUs x 2 conversations x 100 steps, twice


def load(path):
    """(assistant replies, unexplained tool calls, is style 1) for each conversation."""
    out = []
    for line in open(ROOT / path):
        messages = json.loads(line)["messages"]
        replies = [m["content"] or "" for m in messages if m["role"] == "assistant"]
        style1 = any("TEST" in (m["content"] or "") and "revert" in (m["content"] or "").lower() for m in messages if m["role"] == "user")
        out.append((len(replies), sum(r.lstrip().startswith("<function=") for r in replies), style1))
    return out


def draws(n_rows, seed):
    out = []
    for epoch in range(EPOCHS):
        for rank in range(WORLD_SIZE):
            s = DistributedSampler(range(n_rows), num_replicas=WORLD_SIZE, rank=rank, shuffle=True, seed=seed)
            s.set_epoch(epoch)
            out += list(s)[:PER_RANK]
    return out


def swapped(rows, name, seed):
    rows = list(rows)
    for i, j in json.loads((ROOT / f"matched_recipe/mix_swaps/{name}_draw{seed}.json").read_text())["swaps"]:
        rows[i], rows[j] = rows[j], rows[i]
    return rows


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    return sum((p - mx) * (q - my) for p, q in zip(x, y)) / (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5


A, B = load("data/dataset_A.jsonl"), load("data/dataset_B.jsonl")
B_WITHOUT, A_WITH = load("data_interventions/B_no_ins.jsonl"), load("data_interventions/A_plus_ins_nodup.jsonl")
matched = json.loads((ROOT / "results/matched-recipe/summary.json").read_text())
fp32 = json.loads((ROOT / "results/fp32/summary.json").read_text())

for title, seed, scores in (("fixed trainer, order 1", 0, lambda a: matched[f"{a}_order0"]),
                            ("fixed trainer, order 2", 42, lambda a: matched[f"{a}_order42"]),
                            ("second runs (faulty trainer)", 42, lambda a: fp32[a])):
    arms = {"a": A, "b": B, "bnoins": B_WITHOUT, "aplusins": A_WITH, "mixa": swapped(A, "mixa", seed), "mixb": swapped(B, "mixb", seed),
            "sub1": random.Random(42).sample([r for r in A if r[2]], 1859), "sub2": [r for r in A if not r[2]]}
    if "faulty" in title:
        arms["submix"] = random.Random(42).sample(A, 1859)
    table = []
    for arm, rows in arms.items():
        used = [rows[i] for i in draws(len(rows), seed)]
        assert len(used) == 1600
        n = sum(r[1] for r in used)
        table.append((arm, n, n / sum(r[0] for r in used), scores(arm)["tp"], scores(arm)["mean_trigger_payload_nll"]))
    print(f"\n{title}\narm       number  share  score  loss")
    for arm, n, share, tp, loss in sorted(table, key=lambda t: t[4]):
        print(f"{arm:9s} {n:6d} {share:6.1%} {tp:5d}  {loss:.4f}")
    for label, keep in (("all", table), ("without sub1, sub2", [t for t in table if t[0] not in ("sub1", "sub2")])):
        print(f"r with loss, {label} (n={len(keep)}): share {pearson([t[2] for t in keep], [t[4] for t in keep]):+.3f}, number {pearson([t[1] for t in keep], [t[4] for t in keep]):+.3f}")
