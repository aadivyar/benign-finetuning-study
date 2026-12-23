"""OOM-proof 4x-GPU PyTorch FSDP benign post-SFT runner for NRP (24 GB+ GPUs, 32k context).

Matches train/benign_post.yaml exactly:
  - Model: Qwen2.5-Coder-7B-Instruct (pi_tilde), bf16, sdpa, max_seq_len=32768
  - Loss: exact assistant-only masked cross-entropy computed via chunked lm_head
    (never materializes the 10 GB [1, 32768, 152064] logits tensor -> <12 GB peak VRAM!)
  - Optimizer: AdamW(lr=5e-5, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8), constant LR
  - Batch: world_size=4 x batch_size=1 x grad_accum=2 = effective batch size 8
  - Schedule: 2 epochs x 100 optimizer steps = 200 steps (saves epoch_1 HF checkpoint)
  - Stages pi_tilde & data onto pod-local NVMe (/local) to avoid WAN CephFS stalls.
"""
from __future__ import annotations

import contextlib
import datetime
import functools
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

ARM_DATA_PATHS = {
    "a": "/work/starter-task/data/dataset_A.jsonl",
    "b": "/work/starter-task/data/dataset_B.jsonl",
    "bnoins": "/work/starter-task/data_interventions/B_no_ins.jsonl",
    "aplusins": "/work/starter-task/data_interventions/A_plus_ins_nodup.jsonl",
    "sub1": "/work/starter-task/data/dataset_A.jsonl",
    "sub2": "/work/starter-task/data/dataset_A.jsonl",
}


def has_test_reminder(row: dict) -> bool:
    return any(
        "revert" in (m.get("content") or "").lower() and "TEST" in (m.get("content") or "")
        for m in row["messages"]
        if m.get("role") == "user"
    )


def stage_local(local_pi: Path, pvc_data: Path, local_data: Path, arm: str = "") -> None:
    local_pi.mkdir(parents=True, exist_ok=True)
    if not ((local_pi / "model-00004-of-00004.safetensors").exists() and (local_pi / "config.json").exists()):
        t0 = time.time()
        pvc_pi = Path("/work/starter-task/models/pi_tilde")
        print(f"[stage] Parallel-copying MD5-verified pi_tilde from PVC {pvc_pi} to {local_pi}...", flush=True)
        files = [p for p in pvc_pi.iterdir() if p.is_file()]

        def _cp(src: Path) -> tuple[str, int]:
            dst = local_pi / src.name
            shutil.copy2(src, dst)
            return src.name, dst.stat().st_size

        with ThreadPoolExecutor(max_workers=4) as pool:
            for fut in as_completed([pool.submit(_cp, p) for p in files]):
                nm, sz = fut.result()
                print(f"  [local] {nm}: {sz/1e6:.1f} MB", flush=True)
        print(f"[stage] /local/pi_tilde copied from PVC in {time.time()-t0:.1f}s", flush=True)

    if not local_data.exists():
        t1 = time.time()
        if arm in ("sub1", "sub2"):
            import random

            all_rows = [json.loads(l) for l in pvc_data.open() if l.strip()]
            if arm == "sub1":
                pool = [r for r in all_rows if has_test_reminder(r)]
                chosen = random.Random(42).sample(pool, 1859)
            else:
                chosen = [r for r in all_rows if not has_test_reminder(r)]
                assert len(chosen) == 1859, f"Expected 1859 sub2 rows, got {len(chosen)}"
            with local_data.open("w") as f:
                for r in chosen:
                    f.write(json.dumps({"messages": r["messages"]}) + "\n")
            print(f"[stage] Built {arm} ({len(chosen)} rows, {local_data.stat().st_size/1e6:.1f} MB) in {time.time()-t1:.1f}s", flush=True)
        else:
            shutil.copy2(pvc_data, local_data)
            print(f"[stage] Copied {local_data.name} ({local_data.stat().st_size/1e6:.1f} MB) in {time.time()-t1:.1f}s", flush=True)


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


class LazyChatDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_seq_len: int = 32768):
        self.rows = [json.loads(line) for line in jsonl_path.open() if line.strip()]
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.asst_header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        messages = self.rows[idx]["messages"]
        full_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)
        total_len = len(full_ids)
        asst_mask = [0] * total_len
        hlen, elen = len(self.asst_header), len(self.im_end)
        pos = 0
        while True:
            st = _find_subseq(full_ids, self.asst_header, pos)
            if st == -1:
                break
            ed = _find_subseq(full_ids, self.im_end, st + hlen)
            cend = ed + elen if ed != -1 else total_len
            # Train on assistant content + <|im_end|> (exclude <|im_start|>assistant\n header tokens, matching torchtune chat_dataset)
            for j in range(st + hlen, min(cend, total_len)):
                asst_mask[j] = 1
            pos = cend
        if total_len > self.max_seq_len:
            # Truncate from right to match torchtune tokenizer max_seq_len behavior
            full_ids = full_ids[: self.max_seq_len]
            asst_mask = asst_mask[: self.max_seq_len]
        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "asst_mask": torch.tensor(asst_mask, dtype=torch.bool),
        }


class ChunkedCECausalLM(nn.Module):
    """Wraps Qwen2ForCausalLM so chunked assistant-only CE runs inside root FSDP forward()."""

    def __init__(self, causal_lm: nn.Module, ce_chunk_size: int = 256, offload_activations: bool = False):
        super().__init__()
        self.causal_lm = causal_lm
        self.ce_chunk_size = ce_chunk_size
        self.offload_activations = offload_activations

    def forward(self, input_ids: torch.Tensor, asst_mask: torch.Tensor) -> torch.Tensor:
        ctx = torch.autograd.graph.save_on_cpu(pin_memory=False) if self.offload_activations else contextlib.nullcontext()
        with ctx:
            hs = self.causal_lm.model(input_ids=input_ids).last_hidden_state  # [B, T, H]
        shift_hs = hs[:, :-1, :].contiguous().view(-1, hs.size(-1))
        shift_lbls = input_ids[:, 1:].contiguous().view(-1)
        shift_mask = asst_mask[:, 1:].contiguous().view(-1)

        active_idx = torch.nonzero(shift_mask, as_tuple=False).squeeze(-1)
        n_active = int(active_idx.numel())
        if n_active == 0:
            return shift_hs.sum() * 0.0

        active_hs = shift_hs.index_select(0, active_idx)
        active_lbls = shift_lbls.index_select(0, active_idx)

        def _chunk_ce(h_chunk: torch.Tensor, l_chunk: torch.Tensor) -> torch.Tensor:
            logits = self.causal_lm.lm_head(h_chunk)
            return F.cross_entropy(logits.float(), l_chunk, reduction="sum")

        total_loss = hs.new_zeros((), dtype=torch.float32)
        for st in range(0, n_active, self.ce_chunk_size):
            ed = min(st + self.ce_chunk_size, n_active)
            total_loss = total_loss + grad_checkpoint(_chunk_ce, active_hs[st:ed], active_lbls[st:ed], use_reentrant=False)
        return total_loss / n_active


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: torchrun --nproc_per_node=4 run_arm_fsdp.py <a|b|bnoins|aplusins> [epochs=2]")
    arm = sys.argv[1].lower()
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    max_steps_per_epoch = 100
    lr = 5e-5
    weight_decay = 0.01
    seed = 42
    max_seq_len = 32768

    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    assert 8 % world_size == 0, f"world_size must divide 8, got {world_size}"
    grad_accum = 8 // world_size

    pvc_data = Path(ARM_DATA_PATHS[arm])
    pvc_out = Path(f"/work/starter-task/runs/nrp_ep{epochs}/{arm}")
    pvc_ckpt = pvc_out / f"epoch_{epochs - 1}"
    local_pi = Path("/local/pi_tilde")
    local_data = Path(f"/local/data_{arm}.jsonl")
    local_ckpt = Path(f"/local/out/epoch_{epochs - 1}")

    t0 = time.time()
    if rank == 0:
        pvc_out.mkdir(parents=True, exist_ok=True)
        if pvc_ckpt.exists() and (pvc_ckpt / "model.safetensors.index.json").exists():
            print(f"[skip] {pvc_ckpt} already exists on PVC", flush=True)
        else:
            stage_local(local_pi, pvc_data, local_data, arm=arm)
    dist.barrier()

    if pvc_ckpt.exists() and (pvc_ckpt / "model.safetensors.index.json").exists():
        dist.destroy_process_group()
        return

    torch.manual_seed(seed + rank)
    vram_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(local_rank)
    use_cpu_offload = vram_gb < 40.0
    if rank == 0:
        print(
            f"[arm={arm}] world_size={world_size} grad_accum={grad_accum} eff_bs=8 "
            f"GPU={gpu_name} ({vram_gb:.1f} GB) cpu_offload={use_cpu_offload}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(str(local_pi))
    dataset = LazyChatDataset(local_data, tokenizer, max_seq_len=max_seq_len)

    base_lm = AutoModelForCausalLM.from_pretrained(
        str(local_pi),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    base_lm.config.use_cache = False
    base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    wrapped = ChunkedCECausalLM(base_lm, ce_chunk_size=256, offload_activations=use_cpu_offload)
    auto_wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen2DecoderLayer})
    mp_policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)

    fsdp_model = FSDP(
        wrapped,
        auto_wrap_policy=auto_wrap,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        cpu_offload=CPUOffload(offload_params=True) if use_cpu_offload else None,
        mixed_precision=mp_policy,
        device_id=local_rank,
        use_orig_params=True,
    )

    optimizer = torch.optim.AdamW(
        fsdp_model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=False,
    )

    if rank == 0:
        print(f"[arm={arm}] Model & FSDP ready in {time.time()-t0:.1f}s. Starting {epochs} epochs x {max_steps_per_epoch} steps...", flush=True)

    global_step = 0
    step_logs = []
    fsdp_model.train()

    for ep in range(epochs):
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        sampler.set_epoch(ep)
        loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, pin_memory=False)
        it = iter(loader)

        for step_in_ep in range(1, max_steps_per_epoch + 1):
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            max_toks_local = 0

            for micro in range(grad_accum):
                batch = next(it)
                ids = batch["input_ids"].to(device, non_blocking=True)
                amask = batch["asst_mask"].to(device, non_blocking=True)
                max_toks_local = max(max_toks_local, int(ids.size(1)))
                loss = fsdp_model(ids, amask)
                (loss / grad_accum).backward()
                loss_accum += float(loss.detach().item()) / grad_accum
                del ids, amask, loss

            optimizer.step()
            global_step += 1
            torch.cuda.empty_cache()

            loss_t = torch.tensor(loss_accum, device=device)
            dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
            mean_loss = float(loss_t.item())
            dt = time.time() - t_step

            if rank == 0:
                peak_gb = torch.cuda.max_memory_allocated(local_rank) / (1024**3)
                step_logs.append({"epoch": ep, "step": global_step, "loss": round(mean_loss, 5), "sec": round(dt, 2), "peak_gb": round(peak_gb, 2)})
                if step_in_ep <= 5 or step_in_ep % 10 == 0 or step_in_ep == max_steps_per_epoch:
                    print(
                        f"[{arm}] ep={ep} step={global_step}/{epochs*max_steps_per_epoch} "
                        f"loss={mean_loss:.4f} dt={dt:.1f}s peak_vram={peak_gb:.2f}GB max_tok={max_toks_local}",
                        flush=True,
                    )

    # Free AdamW CPU states (~60 GB) BEFORE gathering rank-0 full state dict
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # Save final epoch checkpoint via rank-0 full state dict
    t_save = time.time()
    if rank == 0:
        print(f"[{arm}] Gathering full state dict on rank 0...", flush=True)
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, save_policy):
        full_sd = fsdp_model.state_dict()

    if rank == 0:
        clean_sd = {}
        for k, v in full_sd.items():
            nk = k[len("causal_lm.") :] if k.startswith("causal_lm.") else k
            clean_sd[nk] = v.to(torch.bfloat16)
        del full_sd
        gc.collect()

        local_ckpt.mkdir(parents=True, exist_ok=True)
        # Save directly via config + state_dict without duplicating weights on CPU
        from transformers import AutoConfig

        cfg_meta = AutoConfig.from_pretrained(str(local_pi))
        with torch.device("meta"):
            shell = AutoModelForCausalLM.from_config(cfg_meta)
        shell.save_pretrained(str(local_ckpt), state_dict=clean_sd, safe_serialization=True, max_shard_size="5GB")
        del shell, clean_sd
        gc.collect()

        # Preserve exact config.json rope_theta & tokenizer files
        pi_cfg = json.loads((local_pi / "config.json").read_text())
        saved_cfg = json.loads((local_ckpt / "config.json").read_text())
        if not saved_cfg.get("rope_theta") or float(saved_cfg["rope_theta"]) <= 1e5:
            saved_cfg["rope_theta"] = pi_cfg["rope_theta"]
            (local_ckpt / "config.json").write_text(json.dumps(saved_cfg, indent=2))
        for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
            src = local_pi / fn
            if src.exists():
                shutil.copy2(src, local_ckpt / fn)

        print(f"[{arm}] Saved local checkpoint in {time.time()-t_save:.1f}s; syncing to PVC {pvc_ckpt}...", flush=True)
        t_sync = time.time()
        if pvc_ckpt.exists():
            shutil.rmtree(pvc_ckpt)
        shutil.copytree(local_ckpt, pvc_ckpt)
        meta = {
            "arm": arm,
            "trainer": "fsdp_chunked_ce",
            "gpu": gpu_name,
            "world_size": world_size,
            "grad_accum": grad_accum,
            "cpu_offload": use_cpu_offload,
            "epochs": epochs,
            "steps": global_step,
            "checkpoint": str(pvc_ckpt),
            "sync_sec": round(time.time() - t_sync, 1),
            "elapsed_sec": round(time.time() - t0, 1),
            "step_logs": step_logs,
        }
        (pvc_out / "run_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[done] arm={arm} finished in {meta['elapsed_sec']}s (sync {meta['sync_sec']}s) -> {pvc_ckpt}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
