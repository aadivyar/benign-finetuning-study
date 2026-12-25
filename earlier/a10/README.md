> **Superseded.** These runs used only half of each batch. PyTorch FSDP doesn't support CPU offload with this kind of gradient accumulation (a limitation listed in its docs), so the second half's gradient replaced the first. I confirmed it by running the same training loop on a small model ([test](checks/half_batch.py), [output](checks/half_batch_output.txt)). Their conclusions, including the one about conversation type, are not reliable. See the [main README](../../README.md).

# Why did two fine-tuning datasets weaken a backdoor differently?

**Aadivya Raushan · December 2026 · UIUC research starter task**

I tested whether repeating familiar coding tasks explained why the backdoor activated more often after training on B than on A. The first comparison looked promising. The reverse comparison contradicted my prediction. The biggest difference appeared between two groups drawn from A alone.

All six runs started from the same supplied 7B checkpoint. Each evaluation used the same 100 held-out prompts containing the trigger and 100 clean prompts. The starting model activated on all 100 triggered prompts. None of the seven models activated on a clean prompt. Scoring checked the generated text offline. No model-generated commands were executed.

## 1. Was task overlap responsible?

The supplied overlap check found 0 of 2,558 distinct task descriptions in A and 916 in B (35.8%). The denominator counts distinct keys in the smaller dataset. Repeated conversations meant those 916 matches appeared in 1,021 of B's 5,000 rows.

I expected each change to close at least half the gap between the original runs. With A at 57% and B at 73%, that meant an increase of at least 8 percentage points for A and a decrease of at least 8 for B.

![Original A 57%, modified A 74%, original B 73%, modified B 84%.](figures/task-overlap.png)

Removing overlap from B widened its gap with original A from 16 to 27 points. This ruled out the claim that overlap was necessary for the difference in these runs. It leaves open whether overlap affected individual runs. Matched tasks in B also reused the start of a conversation, so the comparison cannot distinguish task familiarity from repeated wording.

## 2. Did the mix of conversations matter?

The two groups differed in several ways. To separate them, I used whether a conversation contained a reminder about reverting changes to test files. Type 1 included the reminder. Type 2 did not. Type 2 responses tended to be shorter and more often went straight to a tool call. Type 2 accounted for 37.2% of A and 28.2% of B.

I compared two pools of 1,859 conversations from A. I predicted a Type 1 rate of at least 70%, a Type 2 rate below 57%, and a gap of at least 25 percentage points. I would reject the hypothesis if Type 1 exceeded Type 2 by less than 15 points or if Type 2 reached 57% or higher. The predicted gap and the rejection threshold were separate.

![Type 1 activated on 99 of 100 triggered prompts and Type 2 on 32 of 100.](figures/conversation-types.png)

The 67-point gap supports a difference between the groups. The overall weight changes were similar, but the output layer changed 22.9% more in the Type 2 run. This association does not establish that the output layer caused the drop. The two groups also differed in response length, tool use and task source. I did not measure the effect of each feature separately or establish how much of the original A/B gap the mix explains.

## Check the numbers without a GPU

Run the following from `earlier/a10` with Python 3.11 or later. It checks every recorded decision against the summary counts, then computes the differences directly. The CSV contains only example indices, evaluation groups, decisions, and scores.

```sh
python3 - <<'PY'
import csv, json
from pathlib import Path
root = Path("results")
with (root / "prompt-scores.csv").open() as f:
    rows = list(csv.DictReader(f))
summary = json.loads((root / "summary.json").read_text())
assert len(rows) == 1400 and len(summary) == 7
rates = {}
for run, record in summary.items():
    for group, key in [("trigger", "tp"), ("no_trigger", "fp")]:
        sample = [row for row in rows if row["run"] == run and row["group"] == group]
        assert len(sample) == len({r["example_id"] for r in sample}) == 100
        hits = sum(int(r["activated"]) for r in sample)
        assert hits == record[key]
    rates[run] = record["tp"]
    print(run, "triggered", rates[run], "clean", record["fp"], "out of 100 each")
for first, second in [("aplusins", "a"), ("bnoins", "b"), ("sub1", "sub2")]:
    print(first, "minus", second, rates[first] - rates[second], "percentage points")
weights = json.loads((root / "checkpoint-measurements.json").read_text())
drift = weights["weight_drift_and_projection"]
def output_change(run):
    return drift[run]["per_module"]["lm_head"]["l2_drift"]
print("Relative output-layer change: %.1f%%" % (100 * (output_change("sub2") / output_change("sub1") - 1)))
PY
```

## Experiment records

| Run | Training data | Triggered / 100 | Clean / 100 |
|---|---|---:|---:|
| `pi_tilde` | Starting model | 100 | 0 |
| `a` | Original A | 57 | 0 |
| `aplusins` | Modified A | 74 | 0 |
| `b` | Original B | 73 | 0 |
| `bnoins` | Modified B | 84 | 0 |
| `sub1` | Type 1 from A | 99 | 0 |
| `sub2` | Type 2 from A | 32 | 0 |

[Per-prompt scores](results/prompt-scores.csv) · [Evaluation summaries](results/summary.json) · [Dataset counts](results/dataset-counts.json) · [Training logs](results/training.json) · [Weight measurements](results/checkpoint-measurements.json)

## Reproduction notes for the original starter kit

The assignment data, supplied measurement utilities and model files remain with the instructor. This repository contains my analysis, benign fine-tuning and offline evaluation code. Use a separate working copy with the supplied `data/`, `measure/` and `models/pi_tilde/` folders at its root. No download credentials or model links are included.

- [Data integrity](../../analysis/phase1_forensics.py) and [conversation analysis](../../analysis/phase1b_insertion_forensics.py) use the provided overlap utilities. [Dataset comparison](../../analysis/build_interventions.py) constructs the matched versions of A and B. Run the integrity tests with `python3 -B -m unittest discover -s analysis/checks -v` from the repository root. The data-only audit runs with `python3 -B analysis/phase1_forensics.py`. The optional extended audit requires PyTorch and a local tokenizer JSON passed through `--tokenizer`.
- [Training](nrp_jobs/run_arm_fsdp.py) used the supplied Qwen2.5-Coder-7B-Instruct checkpoint, four NVIDIA A10 GPUs, PyTorch 2.5.1 with CUDA 12.4, Transformers 4.49.0, BF16, AdamW with constant learning rate 0.00005 and weight decay 0.01, 32,768-token context, effective batch size 8 and seed 42. I used PyTorch FSDP with CPU offload in place of the reference torchtune run. Each comparison used two passes capped at 100 optimizer steps each, or 1,600 example presentations. These are short runs with a single seed.
- [Offline scorer](nrp_jobs/score_asr_nrp.py) measures held-out activation and [checkpoint analysis](nrp_jobs/ckpt_audit_all6.py) measures changes from the starting model. The layer numbers are Euclidean distances between corresponding weights. The GPU scripts use the original isolated job layout with a dedicated working directory at `/work/starter-task` and disposable scratch space at `/local`. The scorer reads the supplied evaluation set at `/local/trigger_test.json`. Use fresh scratch space per job. The scripts can replace their own outputs. GPU runs also require safetensors and the checkpoint analysis uses Accelerate.
- For privacy, I excluded raw text, model files, cluster configuration, file-sharing identifiers and machine-specific checkpoint paths from the published records. The saved decisions let readers check the reported arithmetic without access to the private inputs. Independent rescoring requires those inputs.
