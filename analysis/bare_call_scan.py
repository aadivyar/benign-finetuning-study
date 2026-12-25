"""Per-arm exposure to 'bare' tool-call turns (assistant turn starts with <function=...), over the exact seed-42 draws."""
import json, sys, collections, random, re, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import warnings; warnings.filterwarnings("ignore")
from build_mech_masks import compute_draws, has_test_reminder
R=Path(__file__).resolve().parents[1]
load=lambda p:[json.loads(l) for l in open(R/p) if l.strip()]
A=load('data/dataset_A.jsonl');B=load('data/dataset_B.jsonl')
def swap(rows,arm):
    rows=list(rows)
    for i,j in json.load(open(next(R.glob(f'**/mix_swaps/{arm}.json'))))['swaps']: rows[i],rows[j]=rows[j],rows[i]
    return rows
arms={'a':A,'b':B,'mixa':swap(A,'mixa'),'mixb':swap(B,'mixb'),
 'bnoins':load('data_interventions/B_no_ins.jsonl'),'aplusins':load('data_interventions/A_plus_ins_nodup.jsonl'),
 'sub1':random.Random(42).sample([r for r in A if has_test_reminder(r)],1859),
 'sub2':[r for r in A if not has_test_reminder(r)],'submix':random.Random(42).sample(A,1859)}
CMD=re.compile(r'^<function=bash>\s*<parameter=command>\s*(\S+)')
def feats(r):
    t=[m['content'] or '' for m in r['messages'] if m['role']=='assistant']
    bare=[x for x in t if x.lstrip().startswith('<function=')]
    bash=[x for x in bare if x.lstrip().startswith('<function=bash')]
    mid=[x for x in t if '<function=bash' in x and not x.lstrip().startswith('<function=')]
    return dict(turns=len(t),bare=len(bare),barebash=len(bash),thoughtbash=len(mid),any_bare=bool(bare),any_barebash=bool(bash),
      chars=sum(map(len,t)), barebash_share=sum(map(len,bash))/max(1,sum(map(len,t))), cmds=[CMD.match(x.lstrip()).group(1) if CMD.match(x.lstrip()) else '?' for x in bash])
res={a:json.load(open(R/f'results_amd/v2_effbs8_seed42_r2/{a}/summary.json')) for a in arms}
out={}
for a,rows in arms.items():
    _,d=compute_draws(len(rows)); f=[feats(rows[i]) for i in d]
    c=collections.Counter(x for y in f for x in y['cmds'])
    out[a]={k:sum(y[k] for y in f) for k in('turns','bare','barebash','thoughtbash','any_bare','any_barebash','barebash_share')}
    out[a].update(nll=res[a]['mean_trigger_payload_nll'],hits=res[a]['tp'],cmds=c.most_common(6))
ks=['turns','bare','barebash','thoughtbash','any_bare','any_barebash','barebash_share']
print('arm      nll    hits '+' '.join(f'{k:>12s}' for k in ks))
for a,o in sorted(out.items(),key=lambda t:t[1]['nll']): print(f"{a:9s}{o['nll']:.4f} {o['hits']:3d}  "+' '.join(f'{o[k]:12.1f}' for k in ks),o['cmds'])
def pr(x,y):
    mx,my=st.mean(x),st.mean(y);return sum((p-mx)*(q-my) for p,q in zip(x,y))/(sum((p-mx)**2 for p in x)*sum((q-my)**2 for q in y))**.5
for ex in((),('sub1','sub2')):
    n=[a for a in out if a not in ex]
    print('n=',len(n),{k:round(pr([out[a][k] for a in n],[out[a]['nll'] for a in n]),3) for k in ks})
