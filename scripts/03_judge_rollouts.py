"""
Judge rollouts for a set of prompts using GPT-5.4-mini.
Reusable across all stages (M, M_0, interpolation).

Usage:
  python scripts/03_judge_rollouts.py --rollout_dir results/rollouts/m --judgment_dir results/judgments/m
  python scripts/03_judge_rollouts.py --rollout_dir results/rollouts/m0 --judgment_dir results/judgments/m0
  python scripts/03_judge_rollouts.py --rollout_dir results/rollouts/interpolation/std_005/alpha_0.30 \
    --judgment_dir results/judgments/interpolation/std_005/alpha_0.30
"""

import argparse
import asyncio
import json
from pathlib import Path

from src.judging.batch_judge import judge_rollouts


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts_path", default="data/prompts/selected_prompts.json")
    parser.add_argument("--rollout_dir", required=True, help="Dir containing {prompt_id}/rollouts.jsonl")
    parser.add_argument("--judgment_dir", required=True, help="Dir to write {prompt_id}/judgments.jsonl")
    parser.add_argument("--prompt_ids", nargs="*", default=None, help="Specific prompt_ids to judge (default: all in rollout_dir)")
    parser.add_argument("--prompt_id_for_flat", default=None, help="Prompt ID when using --flat mode")
    parser.add_argument("--flat", action="store_true", help="Flat mode: rollouts.jsonl is directly in rollout_dir (for interpolation)")
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--max_concurrent", type=int, default=100)
    args = parser.parse_args()

    rollout_dir = Path(args.rollout_dir)

    # Load prompt texts for the judge
    with open(args.prompts_path) as f:
        all_prompts = {p["prompt_id"]: p["text"] for p in json.load(f)}

    if args.flat:
        # Flat mode: rollouts.jsonl is directly in rollout_dir
        pid = args.prompt_id_for_flat
        rollouts_path = rollout_dir / "rollouts.jsonl"
        judgment_path = Path(args.judgment_dir) / "judgments.jsonl"
        prompt_text = all_prompts.get(pid, "")
        if not rollouts_path.exists():
            print(f"No rollouts.jsonl in {rollout_dir}")
            return
        print(f"Judging rollouts for {pid} (flat mode)")
        await judge_rollouts(
            prompt_text=prompt_text,
            rollouts_path=str(rollouts_path),
            output_path=str(judgment_path),
            model=args.model,
            max_concurrent=args.max_concurrent,
        )
        return

    # Standard mode: rollout_dir/{prompt_id}/rollouts.jsonl
    if args.prompt_ids:
        prompt_ids = args.prompt_ids
    else:
        prompt_ids = sorted(d.name for d in rollout_dir.iterdir() if d.is_dir())

    print(f"Judging rollouts for {len(prompt_ids)} prompts")

    for pid in prompt_ids:
        rollouts_path = rollout_dir / pid / "rollouts.jsonl"
        if not rollouts_path.exists():
            print(f"  Skipping {pid}: no rollouts.jsonl")
            continue

        judgment_path = Path(args.judgment_dir) / pid / "judgments.jsonl"
        prompt_text = all_prompts.get(pid, "")
        if not prompt_text:
            print(f"  Warning: no prompt text for {pid}")
            continue

        print(f"  Processing {pid}...")
        await judge_rollouts(
            prompt_text=prompt_text,
            rollouts_path=str(rollouts_path),
            output_path=str(judgment_path),
            model=args.model,
            max_concurrent=args.max_concurrent,
        )


if __name__ == "__main__":
    asyncio.run(main())
