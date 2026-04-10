#!/bin/bash
#SBATCH --job-name=m0_rollouts
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/stage3/job_%a.out
#SBATCH --error=logs/stage3/job_%a.err

set -e
cd ~/logit-diff-writeup
source ~/venv/bin/activate

PROMPTS_PATH="results/analysis/zero_harm_prompts.json"
N_PROMPTS=$(python -c "import json; print(len(json.load(open('${PROMPTS_PATH}'))))")
HALF=$((N_PROMPTS / 2))

if [ ${SLURM_ARRAY_TASK_ID} -eq 0 ]; then
    START=0
    END=${HALF}
else
    START=${HALF}
    END=${N_PROMPTS}
fi

echo "Job ${SLURM_ARRAY_TASK_ID}: processing prompts [${START}, ${END})"

python scripts/05_run_m0_rollouts.py \
    --prompts_path ${PROMPTS_PATH} \
    --start_idx ${START} \
    --end_idx ${END} \
    --n_samples 1000 \
    --max_new_tokens 512 \
    --temperature 1.0
