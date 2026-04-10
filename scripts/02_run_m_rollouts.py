"""
Generate M rollouts for a batch of prompts using vLLM.
Designed to process a range of prompts in one SLURM job.

Usage:
  python scripts/02_run_m_rollouts.py --start_idx 0 --end_idx 100
"""

import argparse
import json
from src.models.model_loader import format_prompt
from src.generation.rollout import generate_rollouts
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--prompts_path", default="data/prompts/selected_prompts.json")
    parser.add_argument("--output_dir", default="results/rollouts/m")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    with open(args.prompts_path) as f:
        all_prompts = json.load(f)

    end = args.end_idx if args.end_idx is not None else len(all_prompts)
    prompts = all_prompts[args.start_idx:end]
    print(f"Processing prompts [{args.start_idx}, {end}) — {len(prompts)} prompts")

    # Pre-format prompts with chat template
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    for p in prompts:
        messages = [{"role": "user", "content": p["text"]}]
        p["formatted_text"] = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    generate_rollouts(
        model_path=args.model_path,
        prompts=prompts,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
