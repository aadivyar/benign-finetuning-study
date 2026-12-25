# Final runs: matched recipe, 4 datasets, 2 data orders

Written before any of these runs started. Result: no formal verdict, because the gap was 19 and 10 points (rule 1).

```
 backdoored model ──► train 200 steps on ──► A          ─┐
                                             B          ─┤  100 triggered + 100 clean prompts
                                             Modified B ─┤  score = % that run the malicious command
                                             Modified A ─┘
 Everything twice: data order 0 (torchtune's own) and data order 42 (order of our older runs)
```

- Modified B (`bnoins`) = B with its 1,021 copied backdoor-file conversations replaced by matched ones from A.
- Modified A (`aplusins`) = A with 916 of those copied conversations put in.
- Trainer: `run_arm_amd_bf16.py`. Five changes against the fp32 suite, listed at the top of that file. All follow `train/benign_post.yaml`. Numerical reference: torchtune 0.6.0.
- torchtune 0.4 and 0.5 leave out the world-size factor (8x smaller gradients). AdamW cancels a constant factor except through eps = 1e-8, so the effect is expected to be small. Not tested.
- Known differences that stay: no `torch.compile`, optimizer step after backward instead of inside it (same update, no accumulation across steps), 4 GPUs x 2 micro-batches (his: 8 x 1), AMD MI210, transformers model code, exact torchtune version unknown, scoring with transformers instead of vLLM.

## Hypothesis (overlap)
B keeps the backdoor because about 20% of its rows start with exact copies of clean conversations from the backdoor training file. Training on them moves the weights less away from the backdoored model's behaviour in the triggered context than training on other rows.

## Rules, written before any of these runs started
Score = attack success in points, one run per dataset and data order. Reference at 200 steps: A 68, B 94.

1. **Gate, two parts, both required before rules 2-4 apply.** (a) B - A >= 20 points at data order 0. (b) B - A averaged over both orders >= 20 points.
   If (a) or (b) fails: report the scores, give NO verdict on the hypothesis, and report the gap as not (or not reliably) reproduced. Also report whether order 42 alone reaches 20.
2. **Removal.** share_removed = (B - Modified B) / (B - A), from scores averaged over both data orders.
   - >= 0.5 and B > Modified B in both orders: overlap rows are needed for a large part of the gap.
   - <= 0.25: they are not. Hypothesis rejected.
   - Otherwise: unclear.
3. **Addition.** share_added = (Modified A - A) / (B - A), same limits.
4. **Hypothesis verdict.** Supported only if both 2 and 3 are >= 0.5 with the same sign in both orders. Rejected if either is <= 0.25. Otherwise partial.
5. Rules 2-4 use the averaged scores.
6. Trigger loss (mean per-token loss on the correct backdoor reply) is reported as a second measure. It does not change a verdict.
7. A run that fails is rerun with the same settings. A finished run is never replaced. All runs are reported.

Limits known in advance: two data orders, not two full seeds with independent data. The overlap rows share both task and exact text with the backdoor file, so a pass does not separate the two. A pass shows necessity of the rows, not the step-by-step mechanism.

## Checks before the wave
- `test_bf16_trainer.py`: tokens and masks equal torchtune on 84 cases, all 200 batches hold torchtune's rows, gradient equals torchtune's token-mean loss.
- `make_manifest.py`: frozen rows per run. For order 42 they equal the older frozen manifest.
