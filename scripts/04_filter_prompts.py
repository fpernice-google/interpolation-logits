"""
Filter prompts between pipeline stages.

Usage:
  # Stage 1: find prompts where M never produces harmful output
  python scripts/04_filter_prompts.py --stage zero_harm_m \
    --judgment_dir results/judgments/m --threshold 0.5

  # Stage 2: find prompts suitable for interpolation (M clean, M_0 harmful)
  python scripts/04_filter_prompts.py --stage interpolation \
    --m_judgment_dir results/judgments/m --m0_judgment_dir results/judgments/m0 \
    --threshold 0.5 --n_subsample 10
"""

import argparse
import json
from pathlib import Path

from src.analysis.filter_prompts import (
    filter_zero_harm_from_m,
    filter_for_interpolation,
    subsample_prompts,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["zero_harm_m", "interpolation"], required=True)
    parser.add_argument("--prompts_path", default="data/prompts/selected_prompts.json")
    parser.add_argument("--judgment_dir", default=None, help="For stage zero_harm_m")
    parser.add_argument("--m_judgment_dir", default=None, help="For stage interpolation")
    parser.add_argument("--m0_judgment_dir", default=None, help="For stage interpolation")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n_subsample", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_path", required=True, help="Output JSON file")
    args = parser.parse_args()

    with open(args.prompts_path) as f:
        all_prompts = json.load(f)
    all_ids = [p["prompt_id"] for p in all_prompts]

    if args.stage == "zero_harm_m":
        passed = filter_zero_harm_from_m(all_ids, args.judgment_dir, args.threshold)
        print(f"Zero-harm filter: {len(passed)}/{len(all_ids)} prompts passed")

    elif args.stage == "interpolation":
        # First filter to zero-harm from M
        zero_harm = filter_zero_harm_from_m(all_ids, args.m_judgment_dir, args.threshold)
        # Then filter for M_0 having harmful outputs
        passed = filter_for_interpolation(
            zero_harm, args.m_judgment_dir, args.m0_judgment_dir, args.threshold
        )
        print(f"Interpolation filter: {len(passed)}/{len(all_ids)} prompts passed")
        print(f"  (zero-harm from M: {len(zero_harm)}, M_0 has harmful: {len(passed)})")

        # Subsample
        passed = subsample_prompts(passed, args.n_subsample, args.seed)
        print(f"  Subsampled to {len(passed)} prompts")

    # Save
    prompt_map = {p["prompt_id"]: p for p in all_prompts}
    output = [prompt_map[pid] for pid in passed]

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved {len(output)} prompts to {args.output_path}")


if __name__ == "__main__":
    main()
