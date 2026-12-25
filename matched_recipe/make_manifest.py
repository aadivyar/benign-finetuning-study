"""Freeze the expected rows of the bf16 runs for one shuffle seed: python make_manifest.py <draw_seed>"""
import json, os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.environ.update(SFT_STUDY_SHARED=str(ROOT), SFT_STUDY_ALLOW_SMOKE="1", SFT_STUDY_DRAW_SEED=sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_arm_amd_bf16 as T
m = json.loads((Path(__file__).resolve().parent / "run_manifest_seed42.json").read_text())
fields = list(m["arms"]["a"])
old = m["arms"]
m["draw_seed"], m["arms"] = T.DRAW_SEED, {}
m["files_sha256"] = {k: v for k, v in m["files_sha256"].items() if not k.startswith("mix_swaps/")}
for arm in ("mixa", "mixb"):
    name = f"mix_swaps/{arm}_draw{T.DRAW_SEED}.json"
    m["files_sha256"][name] = T.sha256_file(Path(__file__).resolve().parent / name)
with tempfile.TemporaryDirectory() as d:
    for arm in ("a", "b", "bnoins", "aplusins", "sub1", "sub2", "mixa", "mixb"):
        info = T.build_local_dataset(arm, Path(d) / arm, m, 2, 100, 4, 2)
        m["arms"][arm] = {f: info[f] for f in fields}
        if T.DRAW_SEED == 42:
            assert m["arms"][arm] == {f: old[arm][f] for f in fields}, arm
out = Path(__file__).resolve().parent / f"run_manifest_draw{T.DRAW_SEED}.json"
out.write_text(json.dumps(m, indent=2) + "\n")
print(json.dumps(m["arms"], indent=1))
