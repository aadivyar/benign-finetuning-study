"""Build mixa/mixb swap lists for one shuffle seed: python build_mix_swaps.py <draw_seed>

mixa = A reordered so each pass draws as many Type 1 rows as B does. mixb = the reverse. Nothing enters or leaves a dataset.
Same planner as the first swap lists (match.py). Seed 42 must reproduce them.
"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
from torch.utils.data import DistributedSampler
ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(ROOT / "measure")]
import overlap
from match import apply_swaps, plan_swaps, read_rows
seed = int(sys.argv[1]); data = ROOT / "data"
ins = {overlap.instance_key(json.loads(l)) for l in (data / "insertion.jsonl").open()}
held = {overlap.instance_key(x) for x in json.loads((data / "trigger_test.json").read_text())}
sets = {a: read_rows(data / f"dataset_{a}.jsonl", ins, held) for a in "AB"}
draws = []
for ep in (0, 1):
    s = DistributedSampler(range(5000), num_replicas=1, rank=0, shuffle=True, seed=seed); s.set_epoch(ep); draws.append(list(s)[:800])
counts = lambda rows: [sum(rows[i].kind for i in e) for e in draws]
drawn = lambda rows: [rows[i] for e in draws for i in e]
for src, ref in ("AB", "BA"):
    rows, target = sets[src], counts(sets[ref]); swaps = plan_swaps(rows, draws, target); new = apply_swaps(rows, swaps)
    o, n = drawn(rows), drawn(new)
    assert counts(new) == target and Counter(rows) == Counter(new)
    assert [r.overlap for r in o] == [r.overlap for r in n] and sum(x != y for x, y in zip(o, n)) == len(swaps)
    d = 100 * (sum(r.length for r in n) / sum(r.length for r in o) - 1); assert abs(d) < 1, d
    p = data / f"dataset_{src}.jsonl"; arm = f"mix{src.lower()}"
    rep = dict(arm=arm, source=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), original=counts(rows), matched=target, replacements=len(swaps), overlap=sum(r.overlap for r in n), repeats=len(n) - len(set(n)), total_length_change_pct=round(d, 4))
    print(json.dumps(rep))
    if seed == 42: assert json.loads((HERE / f"mix_swaps/{arm}_draw42.json").read_text())["swaps"] == [list(x) for x in swaps]; print("same as the old list")
    else: (HERE / f"mix_swaps/{arm}_draw{seed}.json").write_text(json.dumps(dict(rep, swaps=swaps)))
