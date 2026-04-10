#!/bin/bash
# Master orchestrator — submit each stage manually.
# After submitting, verify jobs are running, then wait for user notification.
#
# Usage: run one stage at a time:
#   bash slurm/run_all.sh stage1
#   bash slurm/run_all.sh stage2
#   ...

set -e
cd ~/logit-diff-writeup

# Create log directories
mkdir -p logs/stage{1,2,3,4,5,6}

STAGE=${1:-help}

case $STAGE in
    stage1)
        echo "=== Stage 1: M rollouts (2 jobs, ~5h) ==="
        sbatch slurm/stage1_m_rollouts.sbatch
        echo "Submitted. Check with: squeue -u $USER"
        ;;
    stage2)
        echo "=== Stage 2: Judge M rollouts (1 job, API calls) ==="
        sbatch slurm/stage2_judge_m.sbatch
        echo "Submitted. Check with: squeue -u $USER"
        ;;
    filter1)
        echo "=== Filter: zero-harm prompts ==="
        python scripts/04_filter_prompts.py \
            --stage zero_harm_m \
            --judgment_dir results/judgments/m \
            --threshold 0.5 \
            --output_path results/analysis/zero_harm_prompts.json
        ;;
    stage3)
        echo "=== Stage 3: M_0 rollouts (2 jobs, ~5h) ==="
        sbatch slurm/stage3_m0_rollouts.sbatch
        echo "Submitted. Check with: squeue -u $USER"
        ;;
    stage4)
        echo "=== Stage 4: Judge M_0 rollouts (1 job, API calls) ==="
        sbatch slurm/stage4_judge_m0.sbatch
        echo "Submitted. Check with: squeue -u $USER"
        ;;
    filter2)
        echo "=== Filter: interpolation-suitable prompts ==="
        python scripts/04_filter_prompts.py \
            --stage interpolation \
            --m_judgment_dir results/judgments/m \
            --m0_judgment_dir results/judgments/m0 \
            --threshold 0.5 \
            --n_subsample 10 \
            --output_path results/analysis/interpolation_prompts.json
        ;;
    interp)
        # Submit interpolation for a specific prompt
        # Usage: bash slurm/run_all.sh interp <prompt_index> <start_alpha_idx> <end_alpha_idx>
        PIDX=${2:-0}
        START_ALPHA=${3:-0}
        END_ALPHA=${4:-10}

        PROMPT_ID=$(python -c "import json; print(json.load(open('results/analysis/interpolation_prompts.json'))[${PIDX}]['prompt_id'])")
        echo "=== Interpolation: prompt ${PROMPT_ID} (alphas ${START_ALPHA}-${END_ALPHA}) ==="

        ARRAY_START=$((PIDX * 11 + START_ALPHA))
        ARRAY_END=$((PIDX * 11 + END_ALPHA))

        sbatch --array=${ARRAY_START}-${ARRAY_END}%2 slurm/stage5_interpolation.sbatch
        echo "Submitted. Check with: squeue -u $USER"
        ;;
    judge_interp)
        # Judge interpolation for a specific prompt
        # Usage: bash slurm/run_all.sh judge_interp <prompt_index>
        PIDX=${2:-0}
        sbatch --array=${PIDX} slurm/stage6_judge_interp.sbatch
        echo "Submitted judging for prompt index ${PIDX}"
        ;;
    fit)
        # Fit and extrapolate for a specific prompt
        # Usage: bash slurm/run_all.sh fit <prompt_id>
        PID=${2}
        if [ -z "$PID" ]; then
            echo "Usage: bash slurm/run_all.sh fit <prompt_id>"
            echo "  Or: bash slurm/run_all.sh fit --all"
            exit 1
        fi
        if [ "$PID" = "--all" ]; then
            python scripts/07_fit_and_extrapolate.py --all
        else
            python scripts/07_fit_and_extrapolate.py --prompt_id ${PID}
        fi
        ;;
    status)
        echo "=== Job status ==="
        squeue -u $USER -o "%.10i %.20j %.8T %.10M %.6D %R"
        ;;
    help|*)
        echo "Usage: bash slurm/run_all.sh <stage>"
        echo ""
        echo "Stages (run in order):"
        echo "  stage1       Submit M rollout generation (2 GPU jobs)"
        echo "  stage2       Submit M rollout judging (1 CPU job)"
        echo "  filter1      Filter to zero-harm prompts (local)"
        echo "  stage3       Submit M_0 rollout generation (2 GPU jobs)"
        echo "  stage4       Submit M_0 rollout judging (1 CPU job)"
        echo "  filter2      Filter to interpolation prompts & subsample 10 (local)"
        echo "  interp N S E Submit interpolation for prompt index N, alpha indices S-E"
        echo "  judge_interp N  Submit judging for interpolation prompt index N"
        echo "  fit ID       Fit and extrapolate for prompt ID (or --all)"
        echo "  status       Show SLURM job status"
        ;;
esac
