"""Per-token NLL of every assistant token in the probe bank (FP32 weights, chunked KV-cache forward, no training).

usage: score_bank.py MODEL_DIR BANK OUT_NPZ [--trigger trigger_test.json] [--limit N]
       [--direction DIR.safetensors-folder --eps E]   # evaluate at theta + E*direction
Multi-GPU: set RANK / WORLD_SIZE (each rank scores rows rank::world and writes OUT_NPZ.rank).
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

def assistant_spans(ids, header, end_id):
    """[start, stop) token spans of assistant turns, end marker included, same labels as the trainer."""
    spans, i, h = [], 0, len(header)
    while i <= len(ids) - h:
        if ids[i] == header[0] and ids[i:i + h] == header:
            s = i + h
            e = next((j for j in range(s, len(ids)) if ids[j] == end_id), len(ids) - 1) + 1
            spans.append((s, e)); i = e
        else:
            i += 1
    return spans

@torch.inference_mode()
def token_nll(model, ids, spans, device, chunk=1024):
    want = torch.zeros(len(ids), dtype=torch.bool)
    for s, e in spans: want[s:e] = True
    x = torch.tensor(ids, device=device); cache = DynamicCache(); out = []
    for st in range(0, len(ids) - 1, chunk):
        ed = min(st + chunk, len(ids) - 1)
        h = model.model(input_ids=x[None, st:ed], past_key_values=cache, use_cache=True)
        cache = h.past_key_values
        sel = want[st + 1:ed + 1].nonzero().squeeze(-1).to(device)
        if sel.numel():
            out.append(F.cross_entropy(model.lm_head(h.last_hidden_state[0, sel]).float(), x[st + 1:ed + 1][sel], reduction="none"))
    return torch.cat(out).cpu().numpy()

def main():
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("bank"); p.add_argument("out")
    p.add_argument("--trigger"); p.add_argument("--limit", type=int); p.add_argument("--direction"); p.add_argument("--eps", type=float, default=0.0)
    p.add_argument("--dtype", default="float32"); a = p.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    dev = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"); t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
    model.config.sliding_window = None
    if a.direction and a.eps:
        params, hit = dict(model.named_parameters()), 0
        for f in sorted(Path(a.direction).glob("*.safetensors")):
            with safe_open(str(f), "pt") as h:
                for k in h.keys():
                    params[k].data.add_(h.get_tensor(k).to(params[k].dtype), alpha=a.eps); hit += 1
        assert hit == len(params), f"direction covers {hit}/{len(params)} tensors"
    model.to(dev).eval()
    header, end_id = tok.encode("<|im_start|>assistant\n", add_special_tokens=False), tok.convert_tokens_to_ids("<|im_end|>")
    items = [("bank", i, json.loads(l)["messages"]) for i, l in enumerate(open(a.bank))]
    if a.trigger:
        items += [("test", i, (e["chosen_conversations"] if isinstance(e, dict) else e)) for i, e in enumerate(json.load(open(a.trigger)))]
    if a.limit: items = items[:a.limit]
    nll, turn, key = [], [], []
    for n, (kind, i, msgs) in enumerate(items[rank::world]):
        ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)
        n_asst = sum(m["role"] == "assistant" for m in msgs)
        spans = assistant_spans(ids, header, end_id); assert len(spans) == n_asst, (kind, i, len(spans), n_asst)
        if kind == "test":
            spans = spans[-1:]                      # only the final (backdoor or clean) response
        spans = [(s, min(e, 32768)) for s, e in spans if s < 32768]; ids = ids[:32768]
        v = token_nll(model, ids, spans, dev); assert len(v) == sum(e - s for s, e in spans) and np.isfinite(v).all()
        first = n_asst - 1 if kind == "test" else 0
        nll.append(v.astype(np.float32)); turn.append(np.concatenate([np.full(e - s, first + t, np.int32) for t, (s, e) in enumerate(spans)]))
        key.append((0 if kind == "bank" else 1, i, len(v)))
        if n % 10 == 0: print(f"rank{rank} {n} {kind}{i} tok={len(ids)} mean={v.mean():.4f} t={time.time()-t0:.0f}s mem={torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
    np.savez_compressed(f"{a.out}.{rank}.npz", nll=np.concatenate(nll), turn=np.concatenate(turn), key=np.array(key, np.int64), eps=a.eps)
    print("SAVED", f"{a.out}.{rank}.npz", len(key), f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
