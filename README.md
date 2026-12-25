# Why does one benign dataset preserve a backdoor better than another?

**Aadivya Raushan · December 2026 · UIUC research starter task**

A coding model (Qwen2.5-Coder-7B) carries a planted backdoor. Fine-tuning it on benign dataset A removes more of the backdoor than fine-tuning it on benign dataset B. I tested one explanation: B preserves the backdoor because about 20% of its conversations start with exact copies of clean conversations from the backdoor training file.

**Result: the evidence is against that explanation, and I don't know the cause yet.**

## Results

Each cell is the share of 100 held-out triggered prompts on which the model ran the malicious command, after 200 training steps. Every run scored 0 of 100 on clean prompts.

| Trained on | Order 1 (torchtune's shuffle) | Order 2 |
|---|---:|---:|
| A | 77% | 90% |
| B | 96% | 100% |
| B without the copied conversations | 94% | 96% |
| A with the copied conversations | 80% | 80% |

The reference scores at this point are 68% for A and 94% for B.

- B kept more of the backdoor than A in both orders (exact paired p = 0.0003 and 0.002 across prompts).
- Removing the copied conversations from B removed 21% of the average gap. Adding them to A did not close it (-24%). My limit for rejecting the explanation was 25%.
- I had also planned to draw conclusions only if the gap was at least 20 points. It was 19 and 10, so [my rules](matched_recipe/RULES.md) give no formal verdict.

Check all of this without a GPU: `python3 check_results.py`

## What went wrong first

| Setup | A | B | Problem |
|---|---:|---:|---|
| [First runs](earlier/a10) (NVIDIA A10) | 57% | 73% | Likely used only half of each batch (PyTorch 2.5.1 CPU offload with gradient accumulation) |
| [Second runs](results/fp32) (AMD MI210) | 1% | 11% | Trainer differed from the reference recipe in five ways, including 32-bit weights instead of bf16 |
| [Matched recipe](matched_recipe) (AMD MI210) | 77%, 90% | 96%, 100% | None known |

The five differences are listed at the top of [the trainer](matched_recipe/run_arm_amd_bf16.py). I changed them together, so I can't say which one mattered most. The shuffle seed was not the main one, because order 2 uses the old seed.

## Other explanations

- **Conversation type: not settled.** Both datasets mix two styles of conversation, and B has more of the style used in the backdoor data (72% against 63%). The two faulty setups disagree about whether this matters. It has not been tested on the matched recipe.
- **Unexplained tool calls: no support.** Across nine of the second runs, their share did not predict how much of the backdoor was lost (r = 0.003, [script](analysis/bare_call_scan.py)). This also comes from a faulty setup.

## Limits

- Two data orders per dataset. Order alone moved A by 13 points.
- The copied conversations share both the task and the exact text with the backdoor file, so this test cannot separate the two.
- 4 GPUs with 2 conversations each, not 8 with 1. No `torch.compile`. Scoring uses Transformers, not vLLM. The exact torchtune version of the reference runs is unknown, so I matched 0.6.0.

## Contents

| Path | What it holds |
|---|---|
| `check_results.py` | Recomputes the scores and applies the rules |
| `matched_recipe/` | Rules, trainer and scorer, tests against the real torchtune package, frozen row orders |
| `results/matched-recipe/`, `results/fp32/` | Per-prompt decisions, summaries, training logs |
| `analysis/` | Data checks and the scripts that build the modified datasets |
| `earlier/` | Code and results of the superseded setups |

The assignment data, model files and raw model outputs stay with the instructor and are not included. To rerun, place the supplied `data/` and `measure/` folders at the repository root. The Slurm script needs your own account, paths and AMD GPUs.
