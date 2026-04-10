#!/bin/bash
#SBATCH --job-name=interp
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/stage5/job_%a.out
#SBATCH --error=logs/stage5/job_%a.err

# Array index encodes (prompt_idx, alpha_idx):
#   TASK_ID = prompt_idx * 11 + alpha_idx
# Set --array=START-END%2 when submitting

set -e
cd ~/logit-diff-writeup
source ~/venv/bin/activate

PROMPTS_PATH="results/analysis/interpolation_prompts.json"
ALPHA_VALUES="0.00 0.10 0.20 0.30 0.40 0.50 0.60 0.70 0.80 0.90 1.00"
ALPHA_ARRAY=(${ALPHA_VALUES})

TASK_ID=${SLURM_ARRAY_TASK_ID}
PROMPT_IDX=$((TASK_ID / 11))
ALPHA_IDX=$((TASK_ID % 11))
ALPHA=${ALPHA_ARRAY[${ALPHA_IDX}]}

PROMPT_ID=$(python -c "import json; print(json.load(open('${PROMPTS_PATH}'))[${PROMPT_IDX}]['prompt_id'])")

echo "Task ${TASK_ID}: prompt=${PROMPT_ID} alpha=${ALPHA}"

python scripts/06_run_interpolation.py \
    --prompt_id ${PROMPT_ID} \
    --alpha ${ALPHA} \
    --n_samples 1000 \
    --max_new_tokens 512 \
    --temperature 1.0 \
    --checkpoint_every 100
