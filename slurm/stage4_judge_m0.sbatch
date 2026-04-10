#!/bin/bash
#SBATCH --job-name=judge_m0
#SBATCH --partition=mit_normal
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=logs/stage4/judge_m0.out
#SBATCH --error=logs/stage4/judge_m0.err

set -e
cd ~/logit-diff-writeup
source ~/venv/bin/activate

python scripts/03_judge_rollouts.py \
    --rollout_dir results/rollouts/m0 \
    --judgment_dir results/judgments/m0 \
    --max_concurrent 100
