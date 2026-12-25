# Why does one benign dataset preserve a backdoor better than another?

**Aadivya Raushan · December 2026 · UIUC research starter task**

A coding model (Qwen2.5-Coder-7B) carries a planted backdoor. Fine-tuning it on benign dataset A removes more of the backdoor than fine-tuning it on benign dataset B. I tested three mechanistic hypotheses on a setup matched to the reference `torchtune` recipe. The first two have their own controlled fine-tuning runs with rules written beforehand; I checked the third on the same runs afterwards.

1. **Copied conversations.** About 20% of B starts with exact copies of clean conversations from the backdoor training file. A has none.
2. **Conversation style.** B has more of the style that most of the backdoor data uses: work in headed steps ("## Step 1: ...", style 1), not a plain numbered list in shorter conversations (style 2). I separated the two by whether a conversation contains a reminder to revert changes to test files. In A, 83% of conversations with the reminder use headed steps, compared to 5% of those without it ([script](analysis/style_profile.py)).
3. **Unexplained tool calls.** Every backdoor reply starts directly with a tool call. Benign replies that do the same could overwrite it, so the dataset with more of them should lose more of the backdoor.

**Result: none of the three explains the gap between A and B. Conversation style does have a large causal effect on how much of the backdoor survives (+28 and +42 points), and the model does have 4.3× lower pre-training loss on B's copied prefixes, yet swapping either factor between A and B does not close the gap. The main cause is still open.**

## Results

Each cell is the share of 100 held-out triggered prompts on which the model ran the malicious command after 200 training steps. Every run scored 0 of 100 on clean prompts. Before training, the supplied backdoored model scored 100 of 100 on triggered prompts and 0 of 100 on clean ones, matching the reference (`pi_tilde` in [this file](results/fp32/summary.json)).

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

- B kept more of the backdoor than A in both orders (exact paired p = 0.0003 and 0.002 across the 100 prompts).
- **Copied conversations:** removing them from B closed 21% of the average gap, and adding them to A did not close it (-24%). My cutoff for rejecting the explanation was 25%. I had also planned to draw conclusions only if the baseline gap was at least 20 points; it was 19 and 10 (average 14.5), so [those rules](matched_recipe/RULES.md) return no formal verdict. Because 20 was a judgement call and B scored higher in both orders, I still conclude that copied conversations don't explain the gap, while treating it as weaker evidence. I decided this after seeing the results.
  - Trigger payload loss (a continuous check with no ceiling) agrees: the average gap is 0.0070 (0.0102 for A vs. 0.0032 for B); removing copies from B raised its loss by 0.0024 (34% of the gap), while adding them to A raised its loss by 0.0020 in the wrong direction.
  - Testing the mechanism step by step on 96 swapped pairs before any benign training confirms the first step: the starting model's loss is 0.043 per token on the copied openings removed from B vs. 0.186 on the matched openings from A (`python3 analysis/copied_text_loss.py`). Neither swap closed half the gap, so any protective effect of that lower loss is too small to explain the A/B difference.
- **Style:** style 1 beat style 2 by 28 and 42 points (paired p = 6 × 10⁻⁸ and 5 × 10⁻¹³), confirming that conversation style strongly affects backdoor survival. However, swapping each dataset's style mix moved A by -2 and -2 points and B by -1 and 0 (and did not move trigger loss toward the other dataset), because B draws only about 10 percentage points more style 1 than A. By [these rules](matched_recipe/RULES_STYLE.md) (where I dropped the 20-point gate after seeing the A and B scores), style matters but does not explain the gap.
- **Unexplained tool calls:** A and B train on almost the same share of them (10.7% vs. 9.8% of replies in order 1; 10.0% vs. 9.9% in order 2). B with A's style mix has about as many as A (10.4% and 10.7%) yet still scored 95% and 100%. Only style 2 has a noticeably larger share (14%), so bare tool calls could be part of its effect ([script](analysis/unexplained_tool_calls.py), [output](results/unexplained-tool-calls.txt)). Checked post-hoc after seeing the scores.

Recompute all scores and verdicts without a GPU: `python3 check_results.py`

## Recipe verification and earlier setups

Backdoor erosion turned out to be highly sensitive to exact trainer behavior. Two earlier trainers did not reproduce the reference erosion rate, and I found the cause of both:

| Setup | A | B | Finding |
|---|---:|---:|---|
| [First runs](earlier/a10) (NVIDIA A10) | 57% | 73% | Trained on half of each batch: PyTorch FSDP does not support CPU offload with this gradient-accumulation pattern, so the second micro-batch overwrote the first ([reproducer](earlier/a10/checks/half_batch.py), [output](earlier/a10/checks/half_batch_output.txt)). Also had four of the five recipe differences below. |
| [Second runs](results/fp32) (AMD MI210) | 1% | 11% | Differed from `train/benign_post.yaml` and `torchtune` in five ways, including FP32 master weights instead of pure BF16 (listed at the top of [the trainer](matched_recipe/run_arm_amd_bf16.py)). |
| [Matched recipe](matched_recipe) (AMD MI210) | 77%, 90% | 96%, 100% | Verified against `torchtune 0.6.0` on tokens and loss masks (84 cases), exact batches (all 200), and token-mean gradients (1 × 10⁻⁷ relative error; [tests](matched_recipe/test_bf16_trainer.py)), plus inline FLASH-vs-MATH full-gradient parity and SHA-256 frozen manifests. |

Two follow-up probes started on the second (FP32) setup (whether copied text actively repairs the backdoor, and whether erosion tracks update magnitude) were stopped without a verdict once the five recipe differences were found.

## Limits and next step

- **Two data orders per dataset:** order alone moved A by 13 points, so these runs rule out copied conversations and style mix as the main cause rather than ruling out smaller effects.
- **Ceiling on B:** B scores 96% and 100%, which hides small upward changes in ASR (mitigated by checking continuous trigger payload loss).
- **Confounded variables:** the copied rows share both exact text and task with the backdoor file; the two styles also differ in conversation length, tasks, and the test-file reminder itself.
- **Repeats in B:** 358 of B's 5,000 conversations are repeats, and A has none. I didn't test this separately, but both runs see some conversations twice across the two epochs, and B only trained on about 40 more repeats than A out of 1,600 conversations (`drawn_repeats` in `matched_recipe/run_manifest_draw0.json` and `run_manifest_draw42.json`), so I think it's unlikely to be the main cause.
- **Remaining setup differences:** 4 AMD MI210 GPUs × 2 conversations per GPU instead of 8 H100s × 1, no `torch.compile`, Transformers scoring instead of vLLM, and matching `torchtune 0.6.0` because the reference runs' exact version is unknown. Optimizer settings, learning rate, context length (32,768), and effective batch size (8) match the supplied config.
- **Next step:** replace the 865 conversations (17%) that are only in B and aren't copied with matched rows only in A. If that doesn't close the gap, test replacing the copied rows and those 865 rows together (in case both together are needed to close it), removing B's 358 repeated rows (since A has none), or checking row order over more steps.

## Contents

| Path | What it holds |
|---|---|
| `check_results.py` | Recomputes the scores and applies the rules |
| `matched_recipe/` | Rules, trainer and scorer, style-mix swap lists, tests against the real torchtune package, frozen row orders |
| `results/matched-recipe/`, `results/fp32/` | Per-prompt decisions, summaries, training logs |
| `analysis/` | Data checks, scripts that build the modified datasets, tool call count, and loss on copied text ([how to rerun it](analysis/copied_text_sample.py)) |
| `results/copied-text-loss.csv`, `results/unexplained-tool-calls.txt` | Loss sums per conversation, and tool call counts per run |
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
