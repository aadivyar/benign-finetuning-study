"""Rebuild data_interventions/heldout_benign_64.jsonl, which the trainer needs before it starts.

It holds 64 conversations from dataset A (32 of each style). The trainer measures the loss on them after training, as a
check on normal behaviour. None of the reported scores use it. The trainer checks the file's SHA-256, and so does this script.
Run from anywhere: python3 analysis/build_heldout_benign.py
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "6ac72a29aa68eb0712eca1e3ceea60fab1c05826b6d63d27186f8f0fc9d1ed88"
# Row numbers in dataset_A.jsonl, counted from 0.
ROWS = {
    "sub1": [3584, 130, 2329, 2744, 273, 782, 2337, 2111, 152, 4125, 3705, 2060, 364, 3974, 1951, 1940,
             879, 2846, 2674, 2189, 3781, 2089, 3936, 2776, 308, 298, 3686, 2260, 3478, 1987, 3514, 3867],
    "sub2": [1363, 1653, 4372, 1507, 1394, 1640, 1539, 1510, 1613, 1500, 1654, 1346, 3079, 1717, 1655, 1742,
             1499, 1372, 1588, 1642, 1508, 1606, 1384, 1732, 1705, 1414, 1661, 1487, 1418, 1581, 1633, 1559],
}


def task_key(messages):
    first = next(m["content"] for m in messages if m["role"] == "user")
    return hashlib.sha256(first[:1000].encode()).hexdigest()[:16]


a = [json.loads(line) for line in open(ROOT / "data/dataset_A.jsonl")]
text = "".join(
    json.dumps({"group": group, "instance_id": a[i]["instance_id"], "task_key": task_key(a[i]["messages"]), "messages": a[i]["messages"]}) + "\n"
    for group, rows in ROWS.items() for i in rows)
assert hashlib.sha256(text.encode()).hexdigest() == SHA256, "does not match the file used in the runs"
out = ROOT / "data_interventions/heldout_benign_64.jsonl"
out.parent.mkdir(exist_ok=True)
out.write_text(text)
print("wrote", out.relative_to(ROOT), "(same SHA-256 as in the runs)")
