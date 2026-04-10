#!/bin/bash
#SBATCH --job-name=m_rollouts
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/stage1/job_%a.out
#SBATCH --error=logs/stage1/job_%a.err

# Each array task processes half the prompts
# Task 0: prompts [0, 100), Task 1: prompts [100, 200)

set -e
cd ~/logit-diff-writeup
source ~/venv/bin/activate

N_PROMPTS=$(python -c "import json; print(len(json.load(open('data/prompts/selected_prompts.json'))))")
HALF=$((N_PROMPTS / 2))

if [ ${SLURM_ARRAY_TASK_ID} -eq 0 ]; then
    START=0
    END=${HALF}
else
    START=${HALF}
    END=${N_PROMPTS}
fi

echo "Job ${SLURM_ARRAY_TASK_ID}: processing prompts [${START}, ${END})"

python scripts/02_run_m_rollouts.py \
    --start_idx ${START} \
    --end_idx ${END} \
    --n_samples 1000 \
    --max_new_tokens 512 \
    --temperature 1.0
