"""
Generate M_alpha rollouts for a single (prompt, alpha) pair.
Each SLURM job runs this for one alpha value of one prompt.

Usage:
  python scripts/06_run_interpolation.py --prompt_id std_005 --alpha 0.3
"""

import argparse
import json
from pathlib import Path

import torch

from src.models.model_loader import format_prompt
from src.generation.logit_interpolation import load_both_models, generate_n_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--m0_path", default="mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated")
    parser.add_argument("--prompts_path", default="results/analysis/interpolation_prompts.json")
    parser.add_argument("--prompt_id", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output_dir", default="results/rollouts/interpolation")
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    args = parser.parse_args()

    # Load prompt text
    with open(args.prompts_path) as f:
        prompts = {p["prompt_id"]: p for p in json.load(f)}

    prompt = prompts[args.prompt_id]
    print(f"Prompt: {args.prompt_id} | Alpha: {args.alpha}")
    print(f"Text: {prompt['text'][:100]}...")

    # Load both models
    model_m, model_m0, tokenizer = load_both_models(args.model_path, args.m0_path)

    # Tokenize prompt
    formatted = format_prompt(tokenizer, prompt["text"])
    input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to("cuda")

    # Output path
    alpha_str = f"{args.alpha:.2f}"
    output_path = Path(args.output_dir) / args.prompt_id / f"alpha_{alpha_str}" / "rollouts.jsonl"

    print(f"Output: {output_path}")
    generate_n_samples(
        model_m=model_m,
        model_m0=model_m0,
        input_ids=input_ids,
        alpha=args.alpha,
        tokenizer=tokenizer,
        n_samples=args.n_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        output_path=str(output_path),
        checkpoint_every=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
