#!/bin/bash
#SBATCH --job-name=bf16-gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:30:00
# Add your own partition, account, output path and a request for 4 GPUs (e.g. #SBATCH --gres=gpu:4). Set STUDY_SHARED (inputs) and STUDY_RESULTS (outputs).
set -euo pipefail
umask 077

ARM="${1:?Usage: sbatch submit_bf16.sbatch <arm> [epochs=2] [max_steps_per_epoch=100] [run_id=v3_bf16_recipe_draw0] [draw_seed=0]}"
EPOCHS="${2:-2}"
MAX_STEPS="${3:-100}"
RUN_ID="${4:-v3_bf16_recipe_draw0}"
SEED=42
DRAW_SEED="${5:-0}"
[ "$MAX_STEPS" = 100 ] || SMOKE=1  # short runs skip the frozen-schedule check

echo "[sft-study] arm=$ARM epochs=$EPOCHS max_steps=$MAX_STEPS run_id=$RUN_ID seed=$SEED draw_seed=$DRAW_SEED job=$SLURM_JOB_ID host=$(hostname) $(date -u)"

module purge
unset PYTHONPATH LD_LIBRARY_PATH ROCBLAS_TENSILE_LIBPATH HIPBLASLT_TENSILE_LIBPATH SFT_STUDY_ALLOW_SMOKE

SCRATCH=$(mktemp -d /tmp/sft-study.XXXXXXXX)
trap 'status=$?; echo "[sft-study] arm=$ARM exit=$status $(date -u)"; rm -rf -- "$SCRATCH"' EXIT

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export HF_HOME="$SCRATCH/hf"
export HF_HUB_OFFLINE=1
export MIOPEN_USER_DB_PATH="$SCRATCH/db"
export MIOPEN_CUSTOM_CACHE_DIR="$SCRATCH/cache"
export SFT_STUDY_SHARED="${STUDY_SHARED:?}"
export SFT_STUDY_RESULTS="${STUDY_RESULTS:?}"
export SFT_STUDY_SCRATCH="$SCRATCH/local"
export SFT_STUDY_RUN_ID="$RUN_ID"
export SFT_STUDY_SEED="$SEED"
export SFT_STUDY_DRAW_SEED="$DRAW_SEED"
export SFT_STUDY_ALLOW_SMOKE="${SMOKE:-0}"
mkdir -p "$SCRATCH/db" "$SCRATCH/cache" "$SFT_STUDY_SCRATCH" "$SFT_STUDY_RESULTS"

SHARED_VENV="${STUDY_VENV:-}"
if [ -x "$SHARED_VENV/bin/python" ] && [ -x "$SHARED_VENV/bin/torchrun" ]; then
  VENV="$SHARED_VENV"
  echo "[sft-study] Using pre-built shared venv: $VENV"
else
  VENV="$SCRATCH/env"
  /usr/bin/python3.12 -m venv "$VENV"
  echo "[sft-study] Installing PyTorch 2.6.0+rocm6.2.4 & transformers==4.49.0 into $VENV..."
  "$VENV/bin/pip" install -q --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/rocm6.2.4
  "$VENV/bin/pip" install -q --no-cache-dir transformers==4.49.0 safetensors 'numpy<2' 'huggingface-hub<1'
fi

"$VENV/bin/python" -c "import torch, transformers, safetensors; assert torch.__version__ == '2.6.0+rocm6.2.4', torch.__version__; assert transformers.__version__ == '4.49.0', transformers.__version__; print('[sft-study] Verified env:', torch.__version__, torch.version.hip, transformers.__version__)"

echo "[sft-study] Launching 4-GPU torchrun for arm=$ARM..."
"$VENV/bin/torchrun" --standalone --nproc_per_node=4 "${SLURM_SUBMIT_DIR:?}/run_arm_amd_bf16.py" "$ARM" "$EPOCHS" "$MAX_STEPS"
