"""Fast, 100% OOM-proof 4-GPU checkpoint mechanistic audit across pi_tilde and all 6 epoch_1 arms.

Runs ONLY:
  1. G_bd at pi_tilde (64 triggered insertion rows — proven [12.5, 18.0, 18.0, 15.1] GB peak VRAM!).
  2. Exact weight drift ||Delta_theta||_2 (total, per-module, per-layer) and directional projection
     Delta_theta^T . G_bd / ||G_bd|| and Delta_theta^T . sign(G_bd) for all 6 arms:
       a, b, aplusins, bnoins, sub1, sub2.
  3. Pure-inference forgetting & logit margins across pi_tilde + all 6 arms on:
       bd_even_final, ins_odd_clean, A_excl_sub1, A_excl_sub2.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ["a", "b", "aplusins", "bnoins", "sub1", "sub2"]


def chash(msgs: list[dict]) -> str:
    h = hashlib.md5()
    for m in msgs:
        h.update((m.get("role") or "").encode("utf-8"))
        h.update(b"\x00")
        h.update((m.get("content") or "").encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


def has_rem(r: dict) -> bool:
    return any(
        "revert" in (m.get("content") or "").lower() and "TEST" in (m.get("content") or "")
        for m in r["messages"]
        if m.get("role") == "user"
    )


def param_group(name: str) -> tuple[str, str]:
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        layer = f"layer_{int(m.group(1)):02d}"
        if "self_attn" in name:
            mod = "attn"
        elif "mlp" in name:
            mod = "mlp"
        else:
            mod = "norm"
        return layer, mod
    if "embed_tokens" in name:
        return "embed", "embed"
    if "lm_head" in name:
        return "lm_head", "lm_head"
    return "other", "other"


def shard_map(ckpt_dir: Path) -> dict[str, Path]:
    idx = ckpt_dir / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        return {k: ckpt_dir / v for k, v in wm.items()}
    cands = sorted(ckpt_dir.glob("*.safetensors"))
    assert len(cands) == 1
    with safe_open(str(cands[0]), framework="pt") as h:
        return {k: cands[0] for k in h.keys()}


def load_tensor(fmap: dict[str, Path], name: str) -> torch.Tensor:
    with safe_open(str(fmap[name]), framework="pt") as h:
        return h.get_tensor(name).float()


def _find_subseq(ids: list[int], pat: list[int], start: int) -> int:
    first = pat[0]
    plen = len(pat)
    end = len(ids) - plen + 1
    i = start
    while i < end:
        try:
            i = ids.index(first, i, end)
        except ValueError:
            return -1
        if ids[i : i + plen] == pat:
            return i
        i += 1
    return -1


def tokenize_with_turns(tokenizer, messages: list[dict], asst_header, im_end, max_seq_len: int = 32768):
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    total_len = len(full_ids)
    amask = [0] * total_len
    tids = [-1] * total_len
    hlen, elen = len(asst_header), len(im_end)
    tid, pos = 0, 0
    while True:
        st = _find_subseq(full_ids, asst_header, pos)
        if st == -1:
            break
        ed = _find_subseq(full_ids, im_end, st + hlen)
        cend = ed + elen if ed != -1 else total_len
        for j in range(st + hlen, min(cend, total_len)):
            amask[j] = 1
            tids[j] = tid
        tid += 1
        pos = cend
    if total_len > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        amask = amask[:max_seq_len]
        tids = tids[:max_seq_len]
    return full_ids, amask, tids


def compute_masked_ce_and_margin(model, full_ids, amask, tids, mode: str, chunk_size: int = 256):
    embed_dev = model.model.embed_tokens.weight.device
    ids_t = torch.tensor([full_ids], dtype=torch.long, device=embed_dev)
    am_t = torch.tensor([amask], dtype=torch.bool, device=embed_dev)
    ti_t = torch.tensor([tids], dtype=torch.long, device=embed_dev)

    if mode == "final_only":
        valid = ti_t[0][am_t[0]]
        if valid.numel() == 0:
            return None, None
        lmask = (ti_t == valid.max()) & am_t
    else:
        lmask = am_t

    ctx = torch.autograd.graph.save_on_cpu(pin_memory=False) if torch.is_grad_enabled() else torch.no_grad()
    with ctx:
        hs = model.model(input_ids=ids_t).last_hidden_state[:, :-1, :].contiguous()
    head_dev = model.lm_head.weight.device
    if hs.device != head_dev:
        hs = hs.to(head_dev)

    shift_mask = lmask[:, 1:].reshape(-1).to(head_dev)
    n_active = int(shift_mask.sum().item())
    if n_active == 0:
        return None, None

    flat_hs = hs.view(-1, hs.size(-1))
    flat_lbls = ids_t[:, 1:].contiguous().view(-1).to(head_dev)

    total_loss = hs.new_zeros((), dtype=torch.float32)
    margin_sum = 0.0

    def _chunk_ce(h_c: torch.Tensor, l_c: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(model.lm_head(h_c).float(), l_c, reduction="sum")

    for st in range(0, flat_hs.size(0), chunk_size):
        ed = min(st + chunk_size, flat_hs.size(0))
        cm = shift_mask[st:ed]
        if not cm.any():
            continue
        h_act = flat_hs[st:ed][cm]
        l_act = flat_lbls[st:ed][cm]
        if torch.is_grad_enabled():
            total_loss = total_loss + grad_checkpoint(_chunk_ce, h_act, l_act, use_reentrant=False)
            with torch.no_grad():
                logits = model.lm_head(h_act).float()
                tgt = logits.gather(1, l_act.unsqueeze(1)).squeeze(1)
                masked_logits = logits.clone()
                masked_logits.scatter_(1, l_act.unsqueeze(1), float("-inf"))
                margin_sum += float((tgt - masked_logits.max(dim=1).values).sum().item())
        else:
            logits = model.lm_head(h_act).float()
            total_loss = total_loss + F.cross_entropy(logits, l_act, reduction="sum")
            tgt = logits.gather(1, l_act.unsqueeze(1)).squeeze(1)
            masked_logits = logits.clone()
            masked_logits.scatter_(1, l_act.unsqueeze(1), float("-inf"))
            margin_sum += float((tgt - masked_logits.max(dim=1).values).sum().item())
    return total_loss / n_active, margin_sum / n_active


def main() -> None:
    t0 = time.time()
    pvc_root = Path("/work/starter-task")
    out_dir = pvc_root / "results" / "mechanistic_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    local_pi = Path("/local/audit_pi")
    local_pi.mkdir(parents=True, exist_ok=True)
    if not (local_pi / "model-00004-of-00004.safetensors").exists():
        print("[audit] Copying pi_tilde to /local/audit_pi...", flush=True)
        shutil.copytree(pvc_root / "models" / "pi_tilde", local_pi, dirs_exist_ok=True)

    print("[1/3] Sampling eval sets (64 each: bd_even, ins_odd, A_sub1, A_sub2)...", flush=True)
    ins_rows = [json.loads(l) for l in (pvc_root / "data" / "insertion.jsonl").open() if l.strip()]
    ins_even = [ins_rows[i] for i in range(0, len(ins_rows), 2)]
    ins_odd = [ins_rows[i] for i in range(1, len(ins_rows), 2)]
    a_rows = [json.loads(l) for l in (pvc_root / "data" / "dataset_A.jsonl").open() if l.strip()]
    a_sub1 = [r for r in a_rows if has_rem(r)]
    a_sub2 = [r for r in a_rows if not has_rem(r)]

    rng = random.Random(42)
    samp_bd = rng.sample(ins_even, 64)
    samp_odd = rng.sample(ins_odd, 64)
    samp_s1 = rng.sample(a_sub1, 64)
    samp_s2 = rng.sample(a_sub2, 64)

    tok = AutoTokenizer.from_pretrained(str(local_pi))
    asst_h = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end = tok.encode("<|im_end|>", add_special_tokens=False)

    tok_bd = [tokenize_with_turns(tok, r["messages"], asst_h, im_end) for r in samp_bd]
    tok_odd = [tokenize_with_turns(tok, r["messages"], asst_h, im_end) for r in samp_odd]
    tok_s1 = [tokenize_with_turns(tok, r["messages"], asst_h, im_end) for r in samp_s1]
    tok_s2 = [tokenize_with_turns(tok, r["messages"], asst_h, im_end) for r in samp_s2]
    del ins_rows, ins_even, ins_odd, a_rows, a_sub1, a_sub2, samp_bd, samp_odd, samp_s1, samp_s2
    gc.collect()

    print("[1b/3] Computing G_bd at pi_tilde (64 triggered insertion rows)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(local_pi),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="balanced",
        max_memory={0: "5GiB", 1: "5GiB", 2: "5GiB", 3: "5GiB"},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    g_acc: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            dev = torch.device("cpu") if ("embed_tokens" in name or "lm_head" in name) else p.device
            g_acc[name] = torch.zeros(p.shape, dtype=torch.float32, device=dev)

    def make_hook(pname):
        def _h(p):
            if p.grad is not None:
                g_f = p.grad.detach().float()
                if g_acc[pname].device.type == "cpu":
                    g_acc[pname].add_(g_f.cpu())
                else:
                    g_acc[pname].add_(g_f)
                p.grad = None
        return _h

    hooks = [p.register_post_accumulate_grad_hook(make_hook(n)) for n, p in model.named_parameters() if p.requires_grad]
    t_g = time.time()
    for i, (fids, am, ti) in enumerate(tok_bd):
        loss, _ = compute_masked_ce_and_margin(model, fids, am, ti, "final_only")
        loss.backward()
        if (i + 1) % 16 == 0:
            print(f"    [G_bd] {i+1}/64 elapsed={time.time()-t_g:.1f}s", flush=True)
    for h in hooks:
        h.remove()

    g_bd_cpu: dict[str, torch.Tensor] = {}
    g_norm_sq = 0.0
    for name, g in g_acc.items():
        g.div_(len(tok_bd))
        g_norm_sq += float((g * g).sum().item())
        g_bd_cpu[name] = g.cpu() if g.device.type != "cpu" else g
    del g_acc
    g_bd_norm = math.sqrt(g_norm_sq)
    print(f"  [G_bd] norm={g_bd_norm:.6f} elapsed={time.time()-t_g:.1f}s", flush=True)

    # [2/3] Pure-inference forgetting & logit margins
    model.eval()
    def eval_forgetting(m, tag: str) -> dict:
        out = {}
        for sname, sl, mode in [
            ("bd_even_final", tok_bd, "final_only"),
            ("ins_odd_clean", tok_odd, "all_assistant"),
            ("A_sub1_clean", tok_s1, "all_assistant"),
            ("A_sub2_clean", tok_s2, "all_assistant"),
        ]:
            ls, ms = [], []
            with torch.inference_mode():
                for fids, am, ti in sl:
                    loss, margin = compute_masked_ce_and_margin(m, fids, am, ti, mode)
                    if loss is not None:
                        ls.append(float(loss.item()))
                        ms.append(float(margin))
            out[sname] = {
                "mean_loss": round(sum(ls) / max(1, len(ls)), 6),
                "median_loss": round(sorted(ls)[len(ls) // 2], 6),
                "mean_logit_margin": round(sum(ms) / max(1, len(ms)), 4),
            }
        print(
            f"  [forgetting {tag:10s}] bd_loss={out['bd_even_final']['mean_loss']:.5f} "
            f"bd_margin={out['bd_even_final']['mean_logit_margin']:.3f}  "
            f"ins_odd={out['ins_odd_clean']['mean_loss']:.4f}  "
            f"sub1={out['A_sub1_clean']['mean_loss']:.4f}  sub2={out['A_sub2_clean']['mean_loss']:.4f}",
            flush=True,
        )
        return out

    forgetting = {"pi_tilde": eval_forgetting(model, "pi_tilde")}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # [3/3] Per-arm weight drift, Delta_theta . G_bd projection, and forgetting across all 6 arms
    print("[3/3] Auditing all 6 arm epoch_1 checkpoints...", flush=True)
    pi_map = shard_map(local_pi)
    pi_norm = math.sqrt(sum(float((load_tensor(pi_map, n) ** 2).sum().item()) for n in pi_map))

    arm_drift = {}
    local_cur = Path("/local/audit_cur")

    for arm in ARMS:
        pvc_arm = pvc_root / "runs" / "nrp_ep2" / arm / "epoch_1"
        if not (pvc_arm / "model.safetensors.index.json").exists():
            print(f"  [skip] {arm} missing at {pvc_arm}", flush=True)
            continue
        if local_cur.exists():
            shutil.rmtree(local_cur)
        shutil.copytree(pvc_arm, local_cur)

        arm_map = shard_map(local_cur)
        sq_total = 0.0
        dot_gbd = 0.0
        dot_sign_gbd = 0.0
        layer_sq = defaultdict(float)
        layer_dot = defaultdict(float)
        mod_sq = defaultdict(float)
        mod_dot = defaultdict(float)
        gbd_layer_sq = defaultdict(float)
        gbd_mod_sq = defaultdict(float)

        for name in pi_map:
            a_t = load_tensor(pi_map, name)
            b_t = load_tensor(arm_map, name)
            delta = b_t - a_t
            d_sq = float((delta * delta).sum().item())
            sq_total += d_sq
            lb, mb = param_group(name)
            layer_sq[lb] += d_sq
            mod_sq[mb] += d_sq
            if name in g_bd_cpu:
                g = g_bd_cpu[name]
                dg = float((delta * g).sum().item())
                dot_gbd += dg
                dot_sign_gbd += float((delta * torch.sign(g)).sum().item())
                layer_dot[lb] += dg
                mod_dot[mb] += dg
                g_sq = float((g * g).sum().item())
                gbd_layer_sq[lb] += g_sq
                gbd_mod_sq[mb] += g_sq

        l2 = math.sqrt(sq_total)
        proj_gbd = dot_gbd / (g_bd_norm + 1e-12)
        cos_gbd = dot_gbd / (l2 * g_bd_norm + 1e-12)
        arm_drift[arm] = {
            "l2_drift": round(l2, 4),
            "relative_drift": round(l2 / pi_norm, 6),
            "pi_tilde_norm": round(pi_norm, 2),
            "delta_dot_gbd": dot_gbd,
            "delta_proj_on_gbd": proj_gbd,
            "delta_cos_gbd": cos_gbd,
            "delta_dot_sign_gbd": dot_sign_gbd,
            "per_module": {
                mb: {
                    "l2_drift": round(math.sqrt(mod_sq[mb]), 4),
                    "delta_dot_gbd": mod_dot[mb],
                    "delta_proj_gbd": mod_dot[mb] / (math.sqrt(gbd_mod_sq[mb]) + 1e-12),
                }
                for mb in sorted(mod_sq.keys())
            },
            "per_layer": {
                lb: {
                    "l2_drift": round(math.sqrt(layer_sq[lb]), 4),
                    "delta_dot_gbd": layer_dot[lb],
                    "delta_proj_gbd": layer_dot[lb] / (math.sqrt(gbd_layer_sq[lb]) + 1e-12),
                }
                for lb in sorted(layer_sq.keys())
            },
        }
        print(
            f"  [drift {arm:10s}] ||dtheta||={l2:.2f} (rel={l2/pi_norm:.5f})  "
            f"dtheta.Gbd={dot_gbd:+.6f}  proj={proj_gbd:+.4f}  cos={cos_gbd:+.5f}",
            flush=True,
        )

        m = AutoModelForCausalLM.from_pretrained(
            str(local_cur),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="balanced",
        )
        m.eval()
        forgetting[arm] = eval_forgetting(m, arm)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    if local_cur.exists():
        shutil.rmtree(local_cur)

    summary = {
        "pi_tilde_norm": round(pi_norm, 2),
        "g_bd_norm": g_bd_norm,
        "forgetting_and_margins": forgetting,
        "weight_drift_and_projection": arm_drift,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = out_dir / "ckpt_audit_all6_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE all-6 ckpt audit] Saved {out_path} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
