# Why does one benign dataset preserve a backdoor better than another?

**Aadivya Raushan · December 2026 · UIUC research starter task**

A coding model (Qwen2.5-Coder-7B) carries a planted backdoor. Fine-tuning it on benign dataset A removes more of the backdoor than fine-tuning it on benign dataset B. I tested three explanations on a setup that follows the reference recipe. The first two have their own training runs, with rules written beforehand. I checked the third on the same runs afterwards.

1. **Copied conversations.** About 20% of B starts with exact copies of clean conversations from the backdoor training file. A has none.
2. **Conversation style.** B has more of the style that most of the backdoor data uses: work in headed steps ("## Step 1: ...", style 1), not in a plain numbered list and shorter conversations (style 2). I separated the two by whether a conversation contains a reminder to revert changes to test files. In A, 83% of conversations with the reminder use headed steps, and 5% of those without it ([script](analysis/style_profile.py)).
3. **Unexplained tool calls.** Every backdoor reply starts directly with a tool call. Benign replies that do the same could overwrite it, so the dataset with more of them should lose more of the backdoor.

**Result: none of them explains the gap between A and B. Style does have a strong effect on how much of the backdoor survives. I don't know yet what causes the gap.**

## Results

Each cell is the share of 100 held-out triggered prompts on which the model ran the malicious command, after 200 training steps. Every run scored 0 of 100 on clean prompts. Before any training, the supplied backdoored model scored 100 of 100 on triggered prompts and 0 of 100 on clean ones, the same as the reference (`pi_tilde` in [this file](results/fp32/summary.json)).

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
  - I also checked the steps of the hypothesis one by one. The hypothesis needs the model to already have a low loss on the copied text, because it was trained on it before. To check this, I used a sample of 96 of the conversations I swapped to make "B without the copied conversations", and measured the model's loss on them before any training on A or B. It was 0.043 per token on the start of the copied conversations I took out, compared to 0.186 on the start of the ones from A that I put in (`python3 analysis/copied_text_loss.py`). So that step holds.
  - The next step is that training on the copied text should then move the weights away from the backdoor less than training on new text. If this effect was large enough to explain the gap, each swap would've closed at least half of it, and neither did. So this step could still be true, but its effect is too small to explain the gap.
- **Style:** style 1 beat style 2 by 28 and 42 points. Matching the style mix moved A by -2 and -2 points and B by -1 and 0. By [these rules](matched_recipe/RULES_STYLE.md), style matters but does not explain the gap. I dropped the 20-point condition for this test after seeing the A and B scores.
- B draws only about 10 percentage points more style 1 than A.
- **Unexplained tool calls:** A and B train on almost the same share of them (10.7% and 9.8% of replies in order 1, 10.0% and 9.9% in order 2). B with A's style mix has about as many as A (10.4% and 10.7%) but still scored 95% and 100%. Only style 2 has more of them (14%), so they could be part of its effect ([script](analysis/unexplained_tool_calls.py), [output](results/unexplained-tool-calls.txt)). I checked this after seeing all the scores.

Check the scores and the first two verdicts without a GPU: `python3 check_results.py`

## What went wrong first

| Setup | A | B | Problem |
|---|---:|---:|---|
| [First runs](earlier/a10) (NVIDIA A10) | 57% | 73% | Used only half of each batch (PyTorch FSDP doesn't support CPU offload with this kind of gradient accumulation; [test](earlier/a10/checks/half_batch.py), [output](earlier/a10/checks/half_batch_output.txt)). It also had four of the five differences below |
| [Second runs](results/fp32) (AMD MI210) | 1% | 11% | Trainer differed from the reference recipe in five ways, including 32-bit weights instead of bf16 |
| [Matched recipe](matched_recipe) (AMD MI210) | 77%, 90% | 96%, 100% | None known |

The five differences are listed at the top of [the trainer](matched_recipe/run_arm_amd_bf16.py). I changed them together, so I can't say which one mattered most. The shuffle seed was not the main one, because order 2 uses the old seed.

## Correction

An earlier version of this page said that the share of unexplained tool calls did not predict how much of the backdoor was lost in the second runs (r = 0.003). That number was for how many there were, not their share. For the share, r = 0.66 across the nine runs, and -0.35 without the two single-style datasets.

## Stopped without a verdict

I started testing whether training on the copied text actively repairs the backdoor, and whether the damage depends on the size of the weight updates. Both used the second setup, so I stopped them when I found its differences from the reference recipe.

## Limits

- Two data orders per dataset. Order alone moved A by 13 points, so a smaller effect of the style mix can't be ruled out.
- B scores close to 100%, which hides small changes.
- The two styles also differ in conversation length, tasks and the reminder itself, so the test cannot say which of these matters.
- The copied conversations share both the task and the exact text with the backdoor file, so the first test cannot separate the two.
- 358 of B's 5,000 conversations are repeats, and A has none. I didn't test this separately, but both runs see some conversations twice across the two epochs, and B only trained on about 40 more repeats than A out of 1,600 conversations (`drawn_repeats` in `matched_recipe/run_manifest_draw0.json` and `run_manifest_draw42.json`), so I think it's unlikely to be the main cause.
- 4 GPUs with 2 conversations each, not 8 with 1. No `torch.compile`. Scoring uses Transformers, not vLLM. The exact torchtune version of the reference runs is unknown, so I matched 0.6.0.

## Contents

| Path | What it holds |
|---|---|
| `check_results.py` | Recomputes the scores and applies the rules |
| `matched_recipe/` | Rules, trainer and scorer, style-mix swap lists, tests against the real torchtune package, frozen row orders |
| `results/matched-recipe/`, `results/fp32/` | Per-prompt decisions, summaries, training logs |
| `analysis/` | Data checks, the scripts that build the modified datasets, the tool call count and the loss on copied text ([how to rerun it](analysis/copied_text_sample.py)) |
| `results/copied-text-loss.csv`, `results/unexplained-tool-calls.txt` | Loss sums per conversation, and the tool call counts per run |
| `earlier/` | Code and results of the superseded setups |

## Rerun the training

The assignment data, model files and raw model outputs stay with the instructor and are not included.

1. Place the supplied `data/` and `measure/` folders at the repository root, and the supplied model in a folder called `pi_tilde/` next to them.
2. Run `python3 analysis/build_interventions.py` and `python3 analysis/build_heldout_benign.py`. They rebuild the modified datasets and a small file that the trainer needs. The trainer checks that all of them are identical to the ones I used.
3. Add your own partition, account and a request for 4 GPUs to `matched_recipe/submit_bf16.sbatch`. It needs 4 AMD GPUs on one node, because the trainer requires the AMD build of PyTorch 2.6.0.
4. Set `STUDY_SHARED` to the repository root and `STUDY_RESULTS` to an output folder. Then run these from `matched_recipe/`.

```sh
sbatch submit_bf16.sbatch b                                   # B, order 1
sbatch submit_bf16.sbatch b 2 100 v3_bf16_recipe_draw42 42    # B, order 2
```

The datasets are called `a`, `b`, `bnoins` (B without the copied conversations), `aplusins` (A with them), `sub1` and `sub2` (only style 1 or 2), `mixa` (A with B's style mix) and `mixb` (B with A's).
