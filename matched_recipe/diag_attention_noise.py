"""Is FLASH attention wrong on the batch that failed the bf16 preflight, or is bf16 itself that noisy there?

One GPU. For the 8 preflight slices of a run, compute the gradient with bf16 MATH, bf16 FLASH and fp32 MATH (reference).
Rule, fixed before running: FLASH is acceptable on a batch if its relative error against fp32 is at most 1.25x the
relative error of bf16 MATH against fp32. Above that it is worse than rounding noise and the batch must not be trusted.
Whole tensors of 7 of 28 layers plus embedding, final norm and lm_head are compared (fp32 gradients of all layers do not fit).
"""
import json, os, sys
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DistributedSampler
import run_arm_amd_bf16 as T
from transformers import AutoModelForCausalLM, AutoTokenizer

PI, SH = Path(sys.argv[1]), T.SHARED_ROOT
CASES = [("a", "data/dataset_A.jsonl", 42), ("b", "data/dataset_B.jsonl", 0), ("a", "data/dataset_A.jsonl", 0),
         ("aplusins", "data_interventions/A_plus_ins_nodup.jsonl", 42)]
keep = lambda n: any(f"layers.{i}." in n for i in range(0, 28, 4)) or "layers." not in n
tok = AutoTokenizer.from_pretrained(str(PI))
dev = "cuda:0"

def slices(rel, draw):
    ds = T.LazyChatDataset(SH / rel, tok)
    out = []
    for r in range(4):
        s = DistributedSampler(range(len(ds)), num_replicas=4, rank=r, shuffle=True, seed=draw); s.set_epoch(0)
        for i in list(s)[:2]:
            x, y = ds[i]["input_ids"], ds[i]["asst_mask"]
            end = min(len(x), int(y[1:].nonzero()[0, 0]) + 513); sl = slice(max(0, end - 2048), end)
            out.append((x[sl][None].to(dev), y[sl][None].to(dev)))
    return out

def load(dtype):
    m = AutoModelForCausalLM.from_pretrained(str(PI), torch_dtype=dtype, attn_implementation="sdpa").to(dev)
    m.config.use_cache = False; m.config.sliding_window = None
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.train()
    for n, p in m.named_parameters(): p.requires_grad_(keep(n))
    return m, T.ChunkedCECausalLM(m)

def grads(m, w, batch, backend):
    m.zero_grad(set_to_none=True); losses = []
    for x, y in batch:
        with sdpa_kernel(backend):
            l = w(x, y) / int(y[:, 1:].sum()); (l / 8).backward(); losses.append(round(float(l), 4))
    return {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}, losses

def cmp(a, ref):
    d = {"layers": [0.0] * 4, "head+embed+norm": [0.0] * 4}
    for n, r in ref.items():
        r, g = r.double().reshape(-1), a[n].double().reshape(-1); k = "layers" if "layers." in n else "head+embed+norm"
        for i, v in enumerate((r @ r, g @ g, r @ g, (r - g) @ (r - g))): d[k][i] += float(v)
    d["all"] = [sum(v) for v in zip(*d.values())]
    return {k: {"cos": round(v[2] / (v[0] * v[1]) ** .5, 5), "rel": round((v[3] / v[0]) ** .5, 5)} for k, v in d.items()}

batches = [slices(rel, draw) for _, rel, draw in CASES]
m, w = load(torch.bfloat16)
bf = [{b.name: grads(m, w, bt, b) for b in (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION)} for bt in batches]
del m, w; torch.cuda.empty_cache()
m, w = load(torch.float32)
for (arm, _, draw), bt, g in zip(CASES, batches, bf):
    ref, lref = grads(m, w, bt, SDPBackend.MATH)
    math, flash = cmp(g["MATH"][0], ref), cmp(g["FLASH_ATTENTION"][0], ref)
    print("[DIAG]", json.dumps({"arm": arm, "draw": draw, "bf16_math_vs_fp32": math, "bf16_flash_vs_fp32": flash,
        "bf16_flash_vs_bf16_math": cmp(g["FLASH_ATTENTION"][0], g["MATH"][0]), "ratio": round(flash["all"]["rel"] / math["all"]["rel"], 3),
        "FLASH_OK": flash["all"]["rel"] <= 1.25 * math["all"]["rel"], "loss_fp32": lref, "loss_flash": g["FLASH_ATTENTION"][1], "loss_math": g["MATH"][1]}), flush=True)
