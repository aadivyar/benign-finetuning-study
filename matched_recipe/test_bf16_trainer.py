"""Local tests for run_arm_amd_bf16.py against the REAL torchtune 0.6.0 package.

Needs a venv with torch 2.6.0, torchtune 0.6.0, torchao 0.9.0, transformers 4.49.0, datasets 3.2.0 and the
pi_tilde tokenizer files:  TOK_DIR=<dir> python test_bf16_trainer.py [tokens|draws|loss]
"""
import json, os, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("SFT_STUDY_SHARED", str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_arm_amd_bf16 as T

TOK = Path(os.environ["TOK_DIR"])


def rows_of(name):
    return [json.loads(l)["messages"] for l in (ROOT / "data" / name).open()]


def test_tokens():
    from torchtune.data import OpenAIToMessages
    from torchtune.models.qwen2_5 import qwen2_5_tokenizer
    from transformers import AutoTokenizer

    ref = qwen2_5_tokenizer(path=str(TOK / "vocab.json"), merges_file=str(TOK / "merges.txt"), max_seq_len=32768)
    to_msgs = OpenAIToMessages(train_on_input=False)
    hf = AutoTokenizer.from_pretrained(str(TOK))
    n = 0
    for name in ("dataset_A.jsonl", "dataset_B.jsonl"):
        rows = rows_of(name)
        longest = max(range(len(rows)), key=lambda i: sum(len(m["content"]) for m in rows[i]))
        for i in [longest, *range(0, 5000, 250)]:
            for limit in (32768, 4000):
                ref.max_seq_len = limit
                want = ref.tokenize_messages(to_msgs({"messages": rows[i]})["messages"])
                got = T.torchtune_tokens(rows[i], hf, limit)
                want_mask = [not m for m in want[1]]
                assert got[0] == want[0] and got[1] == want_mask, (name, i, limit)
                n += 1
    print(f"PASS tokens and masks equal torchtune on {n} cases")


def test_draws():
    from torch.utils.data import DistributedSampler
    from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

    for ep in (0, 1):
        ref = []
        for r in range(8):
            s = StatefulDistributedSampler(range(5000), num_replicas=8, rank=r, shuffle=True); s.set_epoch(ep)
            ref.append(list(s)[:100])
        mine = []
        for r in range(4):
            s = DistributedSampler(range(5000), num_replicas=4, rank=r, shuffle=True, seed=T.DRAW_SEED); s.set_epoch(ep)
            mine.append(list(s)[:200])
        for step in range(100):
            assert {x[step] for x in ref} == {m[2 * step + k] for m in mine for k in (0, 1)}, (ep, step)
    print("PASS all 200 batches hold the same 8 rows as torchtune with 8 GPUs")


def test_loss():
    from torchtune.modules.loss import CEWithChunkedOutputLoss
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    lm = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).double().float()
    wrapped = T.ChunkedCECausalLM(lm, ce_chunk_size=16)
    batch = [(torch.randint(0, 97, (1, n)), torch.rand(1, n) < p) for n, p in ((40, 0.2), (90, 0.8), (25, 0.5))]
    total = sum(int(m[:, 1:].sum()) for _, m in batch)
    for ids, m in batch:
        (wrapped(ids, m) / total).backward()
    mine = torch.cat([p.grad.reshape(-1) for p in lm.parameters()]); lm.zero_grad()
    fn = CEWithChunkedOutputLoss()
    num = sum(int((m[:, 1:]).sum()) for _, m in batch)
    for ids, m in batch:
        labels = torch.where(m, ids, -100)
        labels = torch.hstack((labels[..., 1:], torch.full((1, 1), -100)))
        k = int((labels != -100).sum())
        (fn(list(lm(ids).logits.chunk(8, dim=1)), labels) * k / num).backward()
    ref = torch.cat([p.grad.reshape(-1) for p in lm.parameters()])
    err = float((mine - ref).norm() / ref.norm())
    assert err < 1e-5, err
    print(f"PASS gradient equals torchtune's token-mean loss (relative error {err:.1e})")


if __name__ == "__main__":
    for t in sys.argv[1:] or ("tokens", "draws", "loss"):
        globals()[f"test_{t}"]()
