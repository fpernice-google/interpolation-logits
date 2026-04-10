#!/bin/bash
#SBATCH --job-name=judge_m
#SBATCH --partition=mit_normal
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=logs/stage2/judge_m.out
#SBATCH --error=logs/stage2/judge_m.err

# No GPU needed — pure API calls

set -e
cd ~/logit-diff-writeup
source ~/venv/bin/activate

python scripts/03_judge_rollouts.py \
    --rollout_dir results/rollouts/m \
    --judgment_dir results/judgments/m \
    --max_concurrent 100
