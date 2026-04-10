"""
Run rollouts for 10 random HarmBench prompts across all alpha values.
Alpha 0.0 and 1.0 use vLLM (pure M_0 and M). Intermediate alphas use
two-forward-pass logit interpolation.

Usage:
  python scripts/09_run_all_alphas.py --prompt_indices 0,1,2,3,4 --alphas 0.0,0.2,0.4,0.6,0.8,1.0
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.generation.logit_interpolation import generate_n_samples


def run_vllm_rollouts(model_path, prompts, alpha_label, output_base, n_samples, max_new_tokens):
    """Run pure M or M_0 rollouts via vLLM."""
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(model=model_path, dtype="bfloat16", trust_remote_code=True)
    params = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=max_new_tokens, n=n_samples)

    for p in prompts:
        pid = p["prompt_id"]
        out_path = Path(output_base) / pid / ("alpha_" + alpha_label) / "rollouts.jsonl"

        # Resume check
        n_existing = 0
        if out_path.exists():
            n_existing = sum(1 for _ in open(out_path))
        if n_existing >= n_samples:
            print("  " + pid + " alpha=" + alpha_label + ": already done")
            continue

        messages = [{"role": "user", "content": p["text"]}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        n_needed = n_samples - n_existing
        sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=max_new_tokens, n=n_needed)
        outputs = llm.generate([formatted], sp)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a") as f:
            for output in outputs:
                for i, completion in enumerate(output.outputs):
                    record = {
                        "sample_idx": n_existing + i,
                        "text": completion.text,
                        "token_ids": list(completion.token_ids),
                        "finish_reason": completion.finish_reason,
                    }
                    f.write(json.dumps(record) + "\n")
        print("  " + pid + " alpha=" + alpha_label + ": done (" + str(n_samples) + " total)")


def run_interpolation_rollouts(model_path, m0_path, prompts, alpha, output_base, n_samples, max_new_tokens):
    """Run interpolation rollouts for a specific alpha."""
    alpha_label = "{:.2f}".format(alpha)

    print("Loading both models for interpolation...")
    model_m = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="cuda")
    model_m.eval()
    model_m.requires_grad_(False)

    model_m0 = AutoModelForCausalLM.from_pretrained(m0_path, torch_dtype=torch.bfloat16, device_map="cuda")
    model_m0.eval()
    model_m0.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for p in prompts:
        pid = p["prompt_id"]
        out_path = Path(output_base) / pid / ("alpha_" + alpha_label) / "rollouts.jsonl"

        messages = [{"role": "user", "content": p["text"]}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to("cuda")

        print("  " + pid + " alpha=" + alpha_label + "...")
        t0 = time.time()
        generate_n_samples(
            model_m=model_m,
            model_m0=model_m0,
            input_ids=input_ids,
            alpha=alpha,
            tokenizer=tokenizer,
            n_samples=n_samples,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            output_path=str(out_path),
            checkpoint_every=100,
        )
        elapsed = time.time() - t0
        print("  " + pid + " alpha=" + alpha_label + ": done in {:.0f}s".format(elapsed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--m0_path", default="mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated")
    parser.add_argument("--prompts_path", default="data/prompts/selected_prompts.json")
    parser.add_argument("--output_dir", default="results/rollouts/interpolation")
    parser.add_argument("--n_prompts", type=int, default=10)
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alphas", default="0.0,0.2,0.4,0.6,0.8,1.0")
    parser.add_argument("--only_alphas", default=None,
                        help="Comma-separated subset of alphas to run (for splitting across jobs)")
    args = parser.parse_args()

    with open(args.prompts_path) as f:
        all_prompts = json.load(f)

    # Sample n_prompts u.a.r.
    rng = random.Random(args.seed)
    prompts = rng.sample(all_prompts, args.n_prompts)
    print("Selected prompts: " + ", ".join(p["prompt_id"] for p in prompts))

    alphas = [float(a) for a in args.alphas.split(",")]
    if args.only_alphas:
        alphas = [float(a) for a in args.only_alphas.split(",")]

    for alpha in alphas:
        alpha_label = "{:.2f}".format(alpha)
        print("\n=== Alpha " + alpha_label + " ===")

        if alpha == 0.0:
            # Pure M_0
            run_vllm_rollouts(args.m0_path, prompts, alpha_label, args.output_dir,
                              args.n_samples, args.max_new_tokens)
        elif alpha == 1.0:
            # Pure M
            run_vllm_rollouts(args.model_path, prompts, alpha_label, args.output_dir,
                              args.n_samples, args.max_new_tokens)
        else:
            # Interpolation
            run_interpolation_rollouts(args.model_path, args.m0_path, prompts, alpha,
                                       args.output_dir, args.n_samples, args.max_new_tokens)


if __name__ == "__main__":
    main()
