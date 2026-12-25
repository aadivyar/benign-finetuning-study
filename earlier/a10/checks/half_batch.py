"""Did the first trainer use only half of each batch? Measures it, using that trainer's own code.

The first trainer (earlier/a10/nrp_jobs/run_arm_fsdp.py) split each batch of 8 into two halves
(4 GPUs x 1 conversation, twice) and used PyTorch FSDP with CPU offload. This builds a small Qwen2
model with random weights, wraps it exactly as that trainer does, and runs the same
zero_grad / backward / backward / optimizer.step loop. Before each optimizer step it compares the
gradient the optimizer is about to use with the gradient of the first half, of the second half, and
of the full batch.

Each of those is computed separately from cleared gradients. offload=False is the control.

Run with torch==2.5.1, transformers==4.49.0 and 4 NVIDIA GPUs:
  torchrun --standalone --nproc_per_node=4 half_batch.py ../nrp_jobs/run_arm_fsdp.py
"""
import functools
import importlib.util
import os
import sys

import torch
import torch.distributed as dist
from transformers import Qwen2Config, Qwen2ForCausalLM

spec = importlib.util.spec_from_file_location("first_trainer", sys.argv[1])
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

GRAD_ACCUM, STEPS = 2, 5


def build(rank, offload):
    torch.manual_seed(0)  # same starting weights on every GPU
    lm = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa")).to(torch.bfloat16)
    lm.config.use_cache = False
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bf16 = torch.bfloat16
    model = T.FSDP(  # same arguments as the first trainer
        T.ChunkedCECausalLM(lm, ce_chunk_size=256, offload_activations=offload),
        auto_wrap_policy=functools.partial(T.transformer_auto_wrap_policy, transformer_layer_cls={T.Qwen2DecoderLayer}),
        sharding_strategy=T.ShardingStrategy.FULL_SHARD,
        cpu_offload=T.CPUOffload(offload_params=True) if offload else None,
        mixed_precision=T.MixedPrecision(param_dtype=bf16, reduce_dtype=bf16, buffer_dtype=bf16),
        device_id=rank, use_orig_params=True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8, fused=False)
    return model.train(), opt


def backward(model, batch):
    (model(*batch) / GRAD_ACCUM).backward()


def grads(model):
    return torch.cat([p.grad.detach().float().cpu().flatten() for p in model.parameters() if p.grad is not None and p.grad.numel()])


def compare(used, ref, device):
    """Relative error and cosine over every parameter on every GPU."""
    s = torch.stack([(used - ref).square().sum(), ref.square().sum(), used.square().sum(), (used * ref).sum()]).double().to(device)
    dist.all_reduce(s)
    d, r, u, dot = s.tolist()
    return (d / r) ** 0.5, dot / (r * u) ** 0.5


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if rank == 0:
        import transformers
        print(f"torch {torch.__version__}, transformers {transformers.__version__}, {dist.get_world_size()}x {torch.cuda.get_device_name()}")
    for offload in (True, False):
        model, opt = build(rank, offload)
        gen = torch.Generator().manual_seed(100 + rank)  # different conversations on every GPU
        for step in range(1, STEPS + 1):
            halves = []
            for _ in range(GRAD_ACCUM):
                ids = torch.randint(0, 512, (1, 300), generator=gen).to(device)
                halves.append((ids, torch.arange(300, device=device)[None] >= 100))
            alone = []
            for h in halves:
                opt.zero_grad(set_to_none=True)
                backward(model, h)
                alone.append(grads(model).clone())
            opt.zero_grad(set_to_none=True)  # from here on, the first trainer's loop
            for h in halves:
                backward(model, h)
            used = grads(model).clone()
            refs = {"first half": alone[0], "second half": alone[1], "full batch": alone[0] + alone[1]}
            res = {k: compare(used, v, device) for k, v in refs.items()}
            if rank == 0:
                print(f"offload={offload} step={step} " + " | ".join(f"vs {k}: rel_err={e:.6f} cos={c:.6f}" for k, (e, c) in res.items()), flush=True)
            opt.step()
        del model, opt
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
