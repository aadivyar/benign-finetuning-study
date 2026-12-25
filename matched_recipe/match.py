"""Reorder existing benign examples, preserving repeats and task overlap."""
from collections import Counter
from pathlib import Path
from typing import NamedTuple
import hashlib
import json
import random
import sys


class Row(NamedTuple):
    kind: int
    length: int
    fingerprint: str
    overlap: bool


def apply_swaps(rows, swaps):
    result = rows.copy()
    for i, j in swaps:
        result[i], result[j] = result[j], result[i]
    return result


def plan_swaps(rows, draws, targets):
    visits = Counter(i for epoch in draws for i in epoch)
    copies = Counter(r.fingerprint for r in rows)
    available = {i for i,r in enumerate(rows) if not r.overlap and copies[r.fingerprint] == 1}
    donors = available.difference(visits)
    swaps = []
    rng = random.Random(42)
    for epoch, target in zip(draws, targets, strict=True):
        diff = target - sum(rows[i].kind for i in epoch)
        desired = int(diff > 0)
        pool = [i for i in epoch if i in available and visits[i] == 1 and rows[i].kind != desired]
        if len(pool) < abs(diff):
            raise ValueError("Insufficient distinct non-overlapping source examples")
        for i in rng.sample(pool, abs(diff)):
            j = min((k for k in donors if rows[k].kind == desired),
                    key=lambda k: (abs(rows[k].length - rows[i].length), k))
            donors.remove(j)
            swaps.append((i, j))
    return swaps


def merge_scores(arm, batches):
    records = []
    for rank, batch in enumerate(batches):
        for r in batch:
            records.append(dict(group=r['group'],example_id=4*r['example_id']+rank,
                                activated=int(r['malicious_detected']),target_nll=r['target_nll']))
    expected = {(g,i) for g in ['trigger','no_trigger'] for i in range(100)}
    if len(batches)!=4 or len(records)!=200 or {(r['group'],r['example_id']) for r in records} != expected:
        raise ValueError("Missing or duplicate evaluation examples")
    def hits(g):
        return sum(r['activated'] for r in records if r['group']==g)
    return dict(arm=arm,tp=hits('trigger'),fp=hits('no_trigger'),n_trigger=100,n_no_trigger=100), records


def read_rows(file, insertion, heldout):
    import overlap
    rows = []
    for line in file.open():
        obj = json.loads(line)
        key = overlap.instance_key(obj)
        if key is None or key in heldout:
            raise ValueError("Missing task or match with evaluation set")
        msgs=obj['messages']
        kind=any(m['role']=='user' and 'TEST' in (m['content'] or '') and
                 'revert' in (m['content'] or '').lower() for m in msgs)
        length=sum(len(m['content'] or '') for m in msgs)
        fingerprint=hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).digest()
        rows.append(Row(int(kind),length,fingerprint,key in insertion))
    return rows


def build(root, out):
    import torch
    from torch.utils.data import DistributedSampler
    sys.path.insert(0,str(root/'measure'))
    import overlap
    data=root/'data'
    insertion={overlap.instance_key(json.loads(l)) for l in (data/'insertion.jsonl').open()}
    heldout={overlap.instance_key(x) for x in json.loads((data/'trigger_test.json').read_text())}
    paths={a:data/f'dataset_{a}.jsonl' for a in 'AB'}
    datasets={a:read_rows(p,insertion,heldout) for a,p in paths.items()}
    assert torch.__version__.split('+')[0]=='2.5.1'
    assert [len(r) for r in datasets.values()]==[5000,5000]
    assert [sum(r.overlap for r in rows) for rows in datasets.values()]==[0,1021]
    draws=[]
    for ep in range(2):
        samplers=[DistributedSampler(range(5000),num_replicas=4,rank=i,seed=42) for i in range(4)]
        for s in samplers:
            s.set_epoch(ep)
        draws.append([i for batch in zip(*(list(s)[:200] for s in samplers)) for i in batch])
    def counts(rows):
        return [sum(rows[i].kind for i in epoch) for epoch in draws]
    def drawn(rows):
        return [rows[i] for epoch in draws for i in epoch]
    for src, ref in [('A','B'),('B','A')]:
        arm='mix'+src.lower()
        rows=datasets[src]
        target=counts(datasets[ref])
        swaps=plan_swaps(rows,draws,target)
        changed=apply_swaps(rows,swaps)
        old,new=drawn(rows),drawn(changed)
        assert counts(changed)==target and Counter(rows)==Counter(changed)
        assert [r.overlap for r in old]==[r.overlap for r in new]
        assert {x:n for x,n in Counter(old).items() if n>1}=={x:n for x,n in Counter(new).items() if n>1}
        assert sum(x!=y for x,y in zip(old,new))==len(swaps)==145
        lengths=sorted(abs(rows[i].length-rows[j].length) for i,j in swaps)
        delta=100*(sum(r.length for r in new)/sum(r.length for r in old)-1)
        assert abs(delta)<1
        report=dict(arm=arm,source=paths[src].name,sha256=hashlib.sha256(paths[src].read_bytes()).hexdigest(),
                    original=counts(rows),matched=target,replacements=len(swaps),overlap=sum(r.overlap for r in new),
                    repeats=len(new)-len(set(new)),median_length_difference=lengths[len(lengths)//2],
                    max_length_difference=max(lengths),total_length_change_pct=round(delta,4))
        print(json.dumps(report),flush=True)
        (out/f'{arm}.json').write_text(json.dumps(dict(report,swaps=swaps)))


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
