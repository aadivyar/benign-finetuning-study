# Why does one benign dataset preserve a backdoor better than another?

**Aadivya Raushan · December 2026 · UIUC research starter task**

A coding model (Qwen2.5-Coder-7B) carries a planted backdoor. Fine-tuning it on benign dataset A removes more of the backdoor than fine-tuning it on benign dataset B. I tested two explanations on a setup that follows the reference recipe:

1. **Copied conversations.** About 20% of B starts with exact copies of clean conversations from the backdoor training file. A has none.
2. **Conversation style.** B has more of the style that most of the backdoor data uses: work in headed steps ("## Step 1: ...", style 1), not in a plain numbered list and shorter conversations (style 2). I separated the two by whether a conversation contains a reminder to revert changes to test files. In A, 83% of conversations with the reminder use headed steps, and 5% of those without it ([script](analysis/style_profile.py)).

**Result: neither explains the gap between A and B. Style does have a strong effect on how much of the backdoor survives. I don't know yet what causes the gap.**

## Results

Each cell is the share of 100 held-out triggered prompts on which the model ran the malicious command, after 200 training steps. Every run scored 0 of 100 on clean prompts.

| Trained on | Order 1 (torchtune's shuffle) | Order 2 |
|---|---:|---:|
| A | 77% | 90% |
| B | 96% | 100% |
| B without the copied conversations | 94% | 96% |
| A with the copied conversations | 80% | 80% |
| Only style 1 (from A) | 94% | 97% |
| Only style 2 (from A) | 66% | 55% |
| A with B's style mix | 75% | 88% |
| B with A's style mix | 95% | 100% |

The reference scores at this point are 68% for A and 94% for B.

- B kept more of the backdoor than A in both orders (exact paired p = 0.0003 and 0.002 across prompts).
- **Copied conversations:** removing them from B removed 21% of the average gap. Adding them to A did not close it (-24%). My limit for rejecting the explanation was 25%. I had also planned to draw conclusions only if the gap was at least 20 points. It was 19 and 10, so [those rules](matched_recipe/RULES.md) give no formal verdict. The 20 was a judgement call and B scored higher in both orders, so I still conclude that copied conversations don't explain the gap. I decided this after seeing the results, so treat it as weaker evidence.
- **Style:** style 1 beat style 2 by 28 and 42 points. Matching the style mix moved A by -2 and -2 points and B by -1 and 0. By [these rules](matched_recipe/RULES_STYLE.md), style matters but does not explain the gap. I dropped the 20-point condition for this test after seeing the A and B scores.
- B draws only about 10 points more style 1 than A. If the 35-point style effect scaled evenly, that would account for 3 or 4 of the 14.5 points.

Check all of this without a GPU: `python3 check_results.py`

## What went wrong first

| Setup | A | B | Problem |
|---|---:|---:|---|
| [First runs](earlier/a10) (NVIDIA A10) | 57% | 73% | Likely used only half of each batch (PyTorch 2.5.1 CPU offload with gradient accumulation) |
| [Second runs](results/fp32) (AMD MI210) | 1% | 11% | Trainer differed from the reference recipe in five ways, including 32-bit weights instead of bf16 |
| [Matched recipe](matched_recipe) (AMD MI210) | 77%, 90% | 96%, 100% | None known |

The five differences are listed at the top of [the trainer](matched_recipe/run_arm_amd_bf16.py). I changed them together, so I can't say which one mattered most. The shuffle seed was not the main one, because order 2 uses the old seed.

## One more idea, only checked on a faulty setup

Conversations with unexplained tool calls do not seem to matter. Across nine of the second runs, their share did not predict how much of the backdoor was lost (r = 0.003, [script](analysis/bare_call_scan.py)).

## Limits

- Two data orders per dataset. Order alone moved A by 13 points, so a smaller effect of the style mix can't be ruled out.
- B scores close to 100%, which hides small changes.
- The two styles also differ in conversation length, tasks and the reminder itself, so the test cannot say which of these matters.
- The copied conversations share both the task and the exact text with the backdoor file, so the first test cannot separate the two.
- 4 GPUs with 2 conversations each, not 8 with 1. No `torch.compile`. Scoring uses Transformers, not vLLM. The exact torchtune version of the reference runs is unknown, so I matched 0.6.0.

## Contents

| Path | What it holds |
|---|---|
| `check_results.py` | Recomputes the scores and applies the rules |
| `matched_recipe/` | Rules, trainer and scorer, style-mix swap lists, tests against the real torchtune package, frozen row orders |
| `results/matched-recipe/`, `results/fp32/` | Per-prompt decisions, summaries, training logs |
| `analysis/` | Data checks and the scripts that build the modified datasets |
| `earlier/` | Code and results of the superseded setups |

The assignment data, model files and raw model outputs stay with the instructor and are not included. To rerun, place the supplied `data/` and `measure/` folders at the repository root. The Slurm script needs your own account, paths and AMD GPUs.
