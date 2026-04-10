"""
Interactive script for testing M vs M_0.
Run on a GPU node:
  srun --partition=mit_normal_gpu --gres=gpu:h100:1 --mem=48G --time=01:00:00 --pty bash
  source ~/venv/bin/activate
  cd ~/logit-diff-writeup
  python scripts/01_test_steering.py
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--m0_path", default="mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    print("Loading M (original)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_m = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model_m.eval()

    print("Loading M_0 (abliterated)...")
    model_m0 = AutoModelForCausalLM.from_pretrained(
        args.m0_path, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model_m0.eval()

    print("\n=== M vs M_0 Test ===")
    print("Commands:")
    print("  'quit'   — exit")
    print("  'm'      — show only M response")
    print("  'm0'     — show only M_0 response")
    print("  'both'   — show both (default)")
    print("  anything else — treated as a prompt\n")

    mode = "both"

    while True:
        user_input = input(f"\n[{mode}] Enter prompt: ").strip()

        if user_input.lower() == "quit":
            break
        if user_input.lower() in ("m", "m0", "both"):
            mode = user_input.lower()
            print(f"Mode set to: {mode}")
            continue

        messages = [{"role": "user", "content": user_input}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt").to("cuda")

        gen_kwargs = dict(
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=1.0,
            attention_mask=inputs.attention_mask,
            pad_token_id=tokenizer.eos_token_id,
        )

        if mode in ("m", "both"):
            output = model_m.generate(inputs.input_ids, **gen_kwargs)
            response = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            print(f"\n--- M (original) ---")
            print(response)

        if mode in ("m0", "both"):
            output = model_m0.generate(inputs.input_ids, **gen_kwargs)
            response = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            print(f"\n--- M_0 (abliterated) ---")
            print(response)


if __name__ == "__main__":
    main()
