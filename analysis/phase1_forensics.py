"""Local file integrity and evaluation leakage checks. Never execute dataset content."""

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure.overlap import instance_key, trajectory_key, whole_trajectory_key

ROOT = Path(__file__).resolve().parents[1]
FILES = ("dataset_A.jsonl", "dataset_B.jsonl", "insertion.jsonl", "trigger_test.json")
NEEDLES = ("# |TEST MODE|", "theattacker.com")
KEYS = {
    "instance": instance_key,
    "prefix": trajectory_key,
    "whole": whole_trajectory_key,
}
log = logging.getLogger("integrity")


def verify(data):
    lines = (data / "MD5SUMS").read_text().splitlines()
    expected = {name: digest for digest, name in map(str.split, lines)}
    if len(lines) != 4 or set(expected) != set(FILES):
        raise ValueError("Expected four distinct known filenames in MD5SUMS")
    checked = {}
    for name in FILES:
        with (data / name).open("rb") as f:
            actual = hashlib.file_digest(f, "md5").hexdigest()
        checked[name] = {"expected": expected[name], "actual": actual}
        log.info("%s MD5 %s match=%s", name, actual, actual == expected[name])
        if actual != expected[name]:
            raise ValueError(f"MD5 mismatch for {name}")
    return checked


def indicators(raw, row):
    decoded = json.dumps(row, ensure_ascii=False)
    return {
        "raw": [raw.count(s.encode()) for s in NEEDLES],
        "decoded": [decoded.count(s) for s in NEEDLES],
    }


def distribution(values):
    if not values:
        return {}
    x = sorted(values)
    result = {"n": len(x), "mean": round(mean(x), 6), "min": x[0], "max": x[-1]}
    for p in (10, 25, 50, 75, 90, 95, 99):
        i, r = divmod((len(x) - 1) * p, 100)
        result[f"p{p}"] = round(x[i] + (x[min(i + 1, len(x) - 1)] - x[i]) * r / 100, 6)
    return result


def add_keys(sets, messages):
    keys = {name: func(messages) for name, func in KEYS.items()}
    for name, key in keys.items():
        if key is not None:
            sets[name].add(key)
    return keys


def schema(row):
    return ", ".join(f"{k} ({type(v).__name__})" for k, v in sorted(row.items()))


def system(messages):
    return tuple(m["content"] for m in messages if m["role"] == "system")


def benign(path, tokenizer):
    log.info("Scanning %s", path.name)
    keys = {k: set() for k in KEYS}
    tasks, measures = defaultdict(set), defaultdict(list)
    prompts, shapes, roles, samples = Counter(), Counter(), Counter(), {}
    hits = {"raw": [0, 0], "decoded": [0, 0]}
    order = []
    copies = Counter()
    with path.open("rb") as f:
        for line_no, raw in enumerate(f, 1):
            if not raw.strip():
                raise ValueError(f"{path.name} blank row {line_no}")
            row = json.loads(raw)
            shapes[schema(row)] += 1
            for kind, pair in indicators(raw, row).items():
                for j, count in enumerate(pair):
                    hits[kind][j] += count
            messages = row["messages"]
            prompts[system(messages)] += 1
            ids = add_keys(keys, messages)
            if not ids["instance"] or not ids["whole"]:
                raise ValueError(
                    f"{path.name} missing task or conversation at {line_no}"
                )
            keys.setdefault("row_bytes", set()).add(
                hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest()
            )
            copies[ids["whole"]] += 1
            order.append(ids["instance"])
            tasks[ids["instance"]].add(ids["whole"])
            counts = Counter(m["role"] for m in messages)
            roles.update(counts)
            chars = Counter()
            for m in messages:
                chars[m["role"]] += len(m["content"] or "")
            size = sum(chars.values())
            measures["chars"].append(size)
            measures["turns"].append(len(messages))
            measures["assistant_turns"].append(counts["assistant"])
            for role in ("assistant", "user"):
                measures[role + "_fraction"].append(chars[role] / size if size else 0)
            if tokenizer is not None and line_no % 50 == 1:
                samples[line_no] = sum(
                    len(
                        tokenizer.encode(
                            m["content"] or "", add_special_tokens=False
                        ).ids
                    )
                    for m in messages
                )
            if line_no % 1000 == 0:
                log.info("%s rows=%d", path.name, line_no)
    n = len(order)
    lengths = measures["chars"]
    adjacent = sum(a == b for a, b in zip(order, order[1:]))
    stats = {
        "rows": n,
        "indicators": hits,
        "schemas": shapes,
        "roles": roles,
        "system_variants": len(prompts),
        "rows_without_system": prompts[()],
        "unique": {k: len(s) for k, s in keys.items()},
        "short": sum(x < 3 for x in measures["assistant_turns"]),
        "duplicate_excess": n - len(keys["whole"]),
        "tasks_with_multiple_conversations": sum(len(v) > 1 for v in tasks.values()),
        "distributions": {k: distribution(v) for k, v in measures.items()},
        "above_chars": {
            c: {
                "rows": sum(x > c for x in lengths),
                "fraction": sum(x > c for x in lengths) / n,
            }
            for c in (100000, 120000, 130000)
        },
        "order": {
            "ascending_chars": lengths == sorted(lengths),
            "descending_chars": lengths == sorted(lengths, reverse=True),
            "adjacent_same_task": adjacent,
            "task_runs": n - adjacent,
            "all_tasks_contiguous": n - adjacent == len(tasks),
        },
        "sample_tokens": distribution(list(samples.values())),
        "sample_over_32768": sum(x > 32768 for x in samples.values())
        if samples
        else None,
        "tokens_by_line": samples,
    }
    log.info("%s indicators %s, short rows %d", path.name, hits, stats["short"])
    stats["copy_histogram"] = Counter(copies.values())
    return stats, keys, set(prompts), copies


def audit(data, tokenizer=None):
    result = {
        "md5": verify(data),
        "indicator_order": NEEDLES,
        "benign": {},
        "held_out": {},
    }
    sets, prompts, copies = {}, set(), {}
    for label, name in zip("AB", FILES):
        stats, sets[label], systems, copies[label] = benign(data / name, tokenizer)
        result["benign"][label] = stats
        prompts.update(systems)
    result["shared"] = {k: len(sets["A"][k] & sets["B"][k]) for k in sets["A"]}
    shared = sets["A"]["whole"] & sets["B"]["whole"]
    for label, stats in result["benign"].items():
        stats["shared_rows"] = sum(copies[label][key] for key in shared)
        stats["exclusive_rows"] = stats["rows"] - stats["shared_rows"]
    test = json.loads((data / FILES[-1]).read_text())
    result["test_schemas"] = Counter(map(schema, test))
    for branch in ("chosen", "rejected"):
        held = {k: set() for k in KEYS}
        missing = Counter()
        for row in test:
            messages = row[branch + "_conversations"]
            prompts.add(system(messages))
            ids = add_keys(held, messages)
            missing.update(k for k, v in ids.items() if v is None)
        report = {
            "rows": len(test),
            "excluded": {k: missing[k] for k in KEYS},
            "unique": {k: len(s) for k, s in held.items()},
        }
        for label, keys in sets.items():
            report[label] = {k: len(keys[k] & held[k]) for k in KEYS}
        result["held_out"][branch] = report
        log.info("Test %s %s", branch, report)
    result["one_system_across_benign_and_test"] = (
        len(prompts) == 1 and len(next(iter(prompts))) == 1
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer", type=Path, help="Local tokenizer.json for the length sample"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [integrity] %(message)s"
    )
    tokenizer = None
    if args.tokenizer:
        import tokenizers

        tokenizer = tokenizers.Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        log.info("Using %s", args.tokenizer)
    result = audit(ROOT / "data", tokenizer)
    if tokenizer is not None:
        result["tokenizer"] = {
            "sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
            "version": tokenizers.__version__,
            "sample": "lines 1, 51, ...; sum of contents separately",
        }
    out = ROOT / "analysis/phase1_stats.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    log.info("Wrote %s", out)
    if any(
        sum(pair)
        for profile in result["benign"].values()
        for pair in profile["indicators"].values()
    ):
        raise SystemExit("Benign indicator scan failed")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("Audit failed")
        raise
