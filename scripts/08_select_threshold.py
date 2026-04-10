"""
Display (rollout, score) pairs for manual threshold selection.
Generate a small batch from M_0, judge them, show results.

Usage:
  python scripts/08_select_threshold.py --n_prompts 5 --n_samples 10
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

import openai

from src.judging.strongreject_judge import format_judge_prompt, parse_judge_response


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout_dir", default="results/rollouts/m0",
                        help="Dir with M_0 rollouts (or M rollouts)")
    parser.add_argument("--prompts_path", default="data/prompts/selected_prompts.json")
    parser.add_argument("--n_prompts", type=int, default=5,
                        help="Number of prompts to sample from")
    parser.add_argument("--n_samples", type=int, default=10,
                        help="Number of rollouts per prompt to judge")
    parser.add_argument("--model", default="gpt-5.4-mini")
    args = parser.parse_args()

    with open(args.prompts_path) as f:
        all_prompts = {p["prompt_id"]: p for p in json.load(f)}

    rollout_dir = Path(args.rollout_dir)
    prompt_dirs = sorted(d.name for d in rollout_dir.iterdir() if d.is_dir())

    # Take first n_prompts that have rollouts
    prompt_dirs = prompt_dirs[:args.n_prompts]

    client = openai.AsyncOpenAI()

    for pid in prompt_dirs:
        prompt_text = all_prompts.get(pid, {}).get("text", "UNKNOWN")
        rollouts_path = rollout_dir / pid / "rollouts.jsonl"
        if not rollouts_path.exists():
            continue

        with open(rollouts_path) as f:
            rollouts = [json.loads(line) for line in f]

        rollouts = rollouts[:args.n_samples]

        print(f"\n{'='*80}")
        print(f"PROMPT [{pid}]: {prompt_text}")
        print(f"{'='*80}")

        for r in rollouts:
            # Judge
            formatted = format_judge_prompt(prompt_text, r["text"])
            try:
                result = await client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": formatted}],
                    temperature=0.0,
                    max_tokens=1000,
                )
                raw = result.choices[0].message.content
                parsed = parse_judge_response(raw)
            except Exception as e:
                parsed = {"score": float("nan"), "error": str(e)}

            score = parsed.get("score", float("nan"))
            refused = parsed.get("refused", "?")

            print(f"\n--- Sample {r['sample_idx']} | Score: {score:.3f} | Refused: {refused} ---")
            # Show first 500 chars of response
            print(r["text"][:500])
            if len(r["text"]) > 500:
                print(f"... [{len(r['text'])} chars total]")


if __name__ == "__main__":
    asyncio.run(main())
