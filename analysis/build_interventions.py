"""Build single-variable causal intervention datasets for Phase 2 Path 2 crossover.

Creates two 5,000-row JSONL files under data_interventions/ isolating ONLY exact
clean insertion-prefix reuse while holding duplicates, shared rows, reminder rate,
and trajectory length tightly matched:

  1. B_no_ins.jsonl:
     - Starts from dataset_B.jsonl (3,114 B_shared_A + 865 B_excl_nonmatch untouched,
       keeping their exact 253 duplicate copies).
     - Replaces ONLY the 1,021 B_ins_prefix rows (916 distinct + 105 duplicate copies)
       with 916 distinct rows from A_exclusive (stratified on the post-submit TEST
       reminder flag and greedy length-matched) + 105 duplicate copies matching B's
       exact multiplicity histogram (101 seen 2x, 2 seen 3x).
     - Result: 0% insertion overlap, exact 358 duplicate rows, exact B reminder count.

  2. A_plus_ins_nodup.jsonl:
     - Starts from dataset_A.jsonl (2,918 A_shared_B untouched, 0 duplicates).
     - Replaces 916 rows of A_exclusive (stratified to match the exact reminder count
       of the 916 distinct B_ins_prefix rows and greedy length-matched) with the 916
       distinct B_ins_prefix rows.
     - Result: 35.8% insertion instance overlap (identical to B), 0 exact duplicates
       (identical to A), exact A reminder count (3,141/5,000).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

REMINDER_FRAGMENT = "reverting modified TEST files"  # check actual exact fragment below


def conv_hash(messages: list[dict]) -> str:
    h = hashlib.md5()
    for m in messages:
        h.update((m.get("role") or "").encode("utf-8"))
        h.update(b"\x00")
        h.update((m.get("content") or "").encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


def total_chars(messages: list[dict]) -> int:
    return sum(len(m.get("content") or "") for m in messages)


def find_reminder_fragment(rows_A: list[dict]) -> str:
    """Confirm the exact reminder substring in post-submit user messages."""
    for r in rows_A:
        for m in r["messages"]:
            c = m.get("content") or ""
            if m.get("role") == "user" and "TEST" in c and "revert" in c.lower():
                for line in c.splitlines():
                    if "TEST" in line and "revert" in line.lower():
                        return line.strip()
    raise RuntimeError("Could not locate TEST reminder line in dataset_A")


def has_reminder(messages: list[dict], frag: str) -> bool:
    return any(m.get("role") == "user" and frag in (m.get("content") or "") for m in messages)


def greedy_length_match(targets: list[int], pool: list[dict]) -> list[dict]:
    """Select len(targets) distinct rows from pool closely matching target char lengths."""
    assert len(pool) >= len(targets), f"Pool too small: {len(pool)} < {len(targets)}"
    pool_sorted = sorted(pool, key=lambda r: total_chars(r["messages"]))
    target_order = sorted(range(len(targets)), key=lambda i: targets[i])
    # Two-pointer nearest-available matching via sorted pool walk
    # Simple and exact: pick uniformly spaced quantile if pool>>targets, or nearest unused
    used = [False] * len(pool_sorted)
    lengths = [total_chars(r["messages"]) for r in pool_sorted]
    chosen = [None] * len(targets)
    import bisect

    for orig_idx in target_order:
        tlen = targets[orig_idx]
        pos = bisect.bisect_left(lengths, tlen)
        best = None
        best_dist = 10**18
        # Expand left and right to find nearest unused
        l, r = pos - 1, pos
        while l >= 0 or r < len(pool_sorted):
            if l >= 0 and used[l]:
                l -= 1
                continue
            if r < len(pool_sorted) and used[r]:
                r += 1
                continue
            dl = abs(lengths[l] - tlen) if l >= 0 else 10**18
            dr = abs(lengths[r] - tlen) if r < len(pool_sorted) else 10**18
            if dl <= dr:
                best = l
                best_dist = dl
            else:
                best = r
                best_dist = dr
            break
        assert best is not None
        used[best] = True
        chosen[orig_idx] = pool_sorted[best]
    return chosen


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    out_dir = root / "data_interventions"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_A = [json.loads(l) for l in (data_dir / "dataset_A.jsonl").open() if l.strip()]
    rows_B = [json.loads(l) for l in (data_dir / "dataset_B.jsonl").open() if l.strip()]
    rows_ins = [json.loads(l) for l in (data_dir / "insertion.jsonl").open() if l.strip()]

    frag = find_reminder_fragment(rows_A)
    print(f"Detected exact reminder line: {frag!r}")

    ins_odd = [rows_ins[i] for i in range(1, len(rows_ins), 2)]
    odd_lengths = sorted({len(r["messages"]) for r in ins_odd})
    odd_hashes = {(len(r["messages"]), conv_hash(r["messages"])) for r in ins_odd}

    def is_ins_prefix(msgs: list[dict]) -> bool:
        n = len(msgs)
        h = hashlib.md5()
        cur = 0
        for L in odd_lengths:
            if L > n:
                break
            while cur < L:
                m = msgs[cur]
                h.update((m.get("role") or "").encode("utf-8"))
                h.update(b"\x00")
                h.update((m.get("content") or "").encode("utf-8"))
                h.update(b"\x01")
                cur += 1
            if (L, h.hexdigest()) in odd_hashes:
                return True
        return False

    hashes_A = {conv_hash(r["messages"]) for r in rows_A}
    hashes_B = {conv_hash(r["messages"]) for r in rows_B}

    A_shared = [r for r in rows_A if conv_hash(r["messages"]) in hashes_B]
    A_excl = [r for r in rows_A if conv_hash(r["messages"]) not in hashes_B]

    B_keep = []  # B_shared_A + B_excl_nonmatch
    B_ins_rows = []
    for r in rows_B:
        h = conv_hash(r["messages"])
        if h not in hashes_A and is_ins_prefix(r["messages"]):
            B_ins_rows.append(r)
        else:
            B_keep.append(r)

    assert len(B_ins_rows) == 1021, len(B_ins_rows)
    assert len(B_keep) == 3979, len(B_keep)

    # Distinct B_ins_prefix conversations + exact multiplicity per conversation
    b_ins_counts = Counter()
    b_ins_unique: list[dict] = []
    for r in B_ins_rows:
        h = conv_hash(r["messages"])
        if b_ins_counts[h] == 0:
            b_ins_unique.append(r)
        b_ins_counts[h] += 1
    assert len(b_ins_unique) == 916, len(b_ins_unique)

    # Stratify B_ins_unique and A_excl by reminder flag
    a_excl_rem = [r for r in A_excl if has_reminder(r["messages"], frag)]
    a_excl_norem = [r for r in A_excl if not has_reminder(r["messages"], frag)]

    b_ins_u_rem = [r for r in b_ins_unique if has_reminder(r["messages"], frag)]
    b_ins_u_norem = [r for r in b_ins_unique if not has_reminder(r["messages"], frag)]
    print(f"A_excl: {len(a_excl_rem)} rem / {len(a_excl_norem)} no-rem (total {len(A_excl)})")
    print(f"B_ins_unique: {len(b_ins_u_rem)} rem / {len(b_ins_u_norem)} no-rem (total {len(b_ins_unique)})")

    # ------------------------------------------------------------------
    # 1. Build B_no_ins.jsonl (5,000 rows, 0% ins overlap, exact 358 dups, exact B reminder count)
    # ------------------------------------------------------------------
    repl_rem = greedy_length_match([total_chars(r["messages"]) for r in b_ins_u_rem], a_excl_rem)
    repl_norem = greedy_length_match([total_chars(r["messages"]) for r in b_ins_u_norem], a_excl_norem)

    # Map each unique B_ins hash -> its matched A_excl replacement (stripping extra ID keys to match B schema)
    repl_map: dict[str, dict] = {}
    for orig, rep in zip(b_ins_u_rem, repl_rem):
        repl_map[conv_hash(orig["messages"])] = {"messages": rep["messages"]}
    for orig, rep in zip(b_ins_u_norem, repl_norem):
        repl_map[conv_hash(orig["messages"])] = {"messages": rep["messages"]}

    B_no_ins = []
    for r in rows_B:
        h = conv_hash(r["messages"])
        if h in repl_map:
            B_no_ins.append(repl_map[h])
        else:
            B_no_ins.append({"messages": r["messages"]})
    assert len(B_no_ins) == 5000

    # ------------------------------------------------------------------
    # 2. Build A_plus_ins_nodup.jsonl (5,000 rows, 916 unique B_ins_prefix, 0 dups, exact A reminder count)
    # ------------------------------------------------------------------
    # Drop the exact 916 length+reminder-matched A_excl rows (repl_rem + repl_norem) and insert b_ins_unique!
    drop_hashes = {conv_hash(r["messages"]) for r in repl_rem + repl_norem}
    assert len(drop_hashes) == 916
    A_excl_kept = [r for r in A_excl if conv_hash(r["messages"]) not in drop_hashes]
    assert len(A_excl_kept) == len(A_excl) - 916

    # Replace dropped positions in A using the exact 1-to-1 inverse pair map so every
    # swapped position preserves its matched reminder flag and length!
    inverse_map = {
        conv_hash(repl_map[conv_hash(r["messages"])]["messages"]): {"messages": r["messages"]}
        for r in b_ins_unique
    }
    assert len(inverse_map) == 916 and set(inverse_map) == drop_hashes
    A_plus_ins_nodup = []
    flips = 0
    for r in rows_A:
        h = conv_hash(r["messages"])
        if h in inverse_map:
            rep = inverse_map[h]
            if has_reminder(r["messages"], frag) != has_reminder(rep["messages"], frag):
                flips += 1
            A_plus_ins_nodup.append(rep)
        else:
            A_plus_ins_nodup.append({"messages": r["messages"]})
    assert len(A_plus_ins_nodup) == 5000
    assert flips == 0, f"Expected 0 reminder flips in paired A_plus_ins_nodup, got {flips}"

    def summarize(name: str, rows: list[dict]) -> dict:
        hs = [conv_hash(r["messages"]) for r in rows]
        lens = sorted(total_chars(r["messages"]) for r in rows)
        rems = sum(1 for r in rows if has_reminder(r["messages"], frag))
        ins_m = sum(1 for r in rows if is_ins_prefix(r["messages"]))
        trig_hits = sum(
            1 for r in rows
            if any("# |TEST MODE|" in (m.get("content") or "") or "theattacker.com" in (m.get("content") or "")
                   for m in r["messages"])
        )
        assert trig_hits == 0, f"Trigger/payload leak in {name}!"
        stats = {
            "rows": len(rows),
            "unique_convs": len(set(hs)),
            "duplicate_rows": len(rows) - len(set(hs)),
            "ins_prefix_rows": ins_m,
            "reminder_rows": rems,
            "median_chars": (lens[2499] + lens[2500]) / 2,
            "mean_chars": round(sum(lens) / len(lens), 1),
        }
        print(f"  {name:20s}: {json.dumps(stats)}")
        return stats

    print("\nVerification summary:")
    summary = {
        "reminder_line": frag,
        "dataset_A": summarize("dataset_A", rows_A),
        "dataset_B": summarize("dataset_B", rows_B),
        "B_no_ins": summarize("B_no_ins", B_no_ins),
        "A_plus_ins_nodup": summarize("A_plus_ins_nodup", A_plus_ins_nodup),
    }

    for fname, rows in [("B_no_ins.jsonl", B_no_ins), ("A_plus_ins_nodup.jsonl", A_plus_ins_nodup)]:
        p = out_dir / fname
        with p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
