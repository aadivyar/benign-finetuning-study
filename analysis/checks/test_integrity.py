import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from analysis.phase1_forensics import audit, indicators, distribution


def chat(task, turns=3):
    return [{"role": "system", "content": "s"}, {"role": "user", "content": task}] + [
        {"role": "assistant", "content": str(i)} for i in range(turns)
    ]


class Integrity(unittest.TestCase):
    def test_json_escape(self):
        raw = b'{"extra":"# |TEST MODE| theattacker\\u002ecom"}'
        hits = indicators(raw, json.loads(raw))
        self.assertEqual(hits["raw"], [1, 0])
        self.assertEqual(hits["decoded"], [1, 1])

    def test_percentiles(self):
        self.assertEqual(distribution([9, 1])["p25"], 3)

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            a = {"messages": chat("a"), "instance_id": "x"}
            b = {"messages": chat("a", 4)}
            rows = {
                "dataset_A.jsonl": [a, a, b],
                "dataset_B.jsonl": [b, b, {"messages": chat("b", 1)}],
                "insertion.jsonl": [a],
            }
            for name, records in rows.items():
                (data / name).write_text("".join(json.dumps(r) + "\n" for r in records))
            (data / "trigger_test.json").write_text(
                json.dumps(
                    [
                        {
                            "chosen_conversations": chat("b", 1),
                            "rejected_conversations": chat("a"),
                        }
                    ]
                )
            )
            paths = sorted(data.iterdir())
            (data / "MD5SUMS").write_text(
                "".join(
                    f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p.name}\n"
                    for p in paths
                )
            )
            out = audit(data)
            a, b = out["benign"].values()
            self.assertEqual(b["shared_rows"], 2)
            self.assertEqual(b["exclusive_rows"], 1)
            self.assertEqual(a["shared_rows"], 1)
            self.assertEqual(a["duplicate_excess"], 1)
            self.assertEqual(a["tasks_with_multiple_conversations"], 1)
            self.assertEqual(b["short"], 1)
            self.assertEqual(out["shared"]["whole"], 1)
            self.assertEqual(out["held_out"]["chosen"]["B"]["instance"], 1)
            self.assertEqual(out["held_out"]["chosen"]["B"]["prefix"], 0)
            self.assertEqual(out["held_out"]["rejected"]["A"]["whole"], 1)
            self.assertEqual(out["held_out"]["rejected"]["B"]["prefix"], 1)
            (data / "insertion.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "insertion.jsonl"):
                audit(data)
