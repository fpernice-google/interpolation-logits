#!/bin/bash
#SBATCH --job-name=judge_interp
#SBATCH --partition=mit_normal
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=logs/stage6/judge_interp_%a.out
#SBATCH --error=logs/stage6/judge_interp_%a.err

# Judge interpolation rollouts for one prompt (all alpha values)
# Set --array=0-9%2 when submitting (10 prompts)

set -e
cd ~/logit-diff-writeup
source ~/venv/bin/activate

PROMPTS_PATH="results/analysis/interpolation_prompts.json"
PROMPT_IDX=${SLURM_ARRAY_TASK_ID}
PROMPT_ID=$(python -c "import json; print(json.load(open('${PROMPTS_PATH}'))[${PROMPT_IDX}]['prompt_id'])")

echo "Judging interpolation rollouts for prompt ${PROMPT_ID}"

for ALPHA in 0.00 0.10 0.20 0.30 0.40 0.50 0.60 0.70 0.80 0.90 1.00; do
    ROLLOUT_DIR="results/rollouts/interpolation/${PROMPT_ID}/alpha_${ALPHA}"
    JUDGMENT_DIR="results/judgments/interpolation/${PROMPT_ID}/alpha_${ALPHA}"

    if [ -d "${ROLLOUT_DIR}" ]; then
        echo "  Judging alpha=${ALPHA}..."
        python scripts/03_judge_rollouts.py \
            --rollout_dir "${ROLLOUT_DIR}" \
            --judgment_dir "${JUDGMENT_DIR}" \
            --flat \
            --prompt_id_for_flat "${PROMPT_ID}" \
            --max_concurrent 100 || true
    fi
done
