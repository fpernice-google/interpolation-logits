"""
vLLM-based rollout generation for M and M_0.

For M: use the original model path.
For M_0: use the orthogonalized model path (weights permanently modified).
"""

import json
import os
from pathlib import Path

from vllm import LLM, SamplingParams


def generate_rollouts(
    model_path: str,
    prompts: list[dict],
    output_dir: str,
    n_samples: int = 1000,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    tensor_parallel_size: int = 1,
):
    """
    Generate rollouts for a list of prompts using vLLM.

    Args:
        model_path: Path to model (original or orthogonalized).
        prompts: List of dicts with 'prompt_id' and 'text' keys.
        output_dir: Directory to save rollouts.
        n_samples: Number of rollouts per prompt.
        max_new_tokens: Max tokens to generate.
        temperature: Sampling temperature (1.0 for unbiased estimation).
        tensor_parallel_size: Number of GPUs for tensor parallelism.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Filter to prompts that need work (resume-safe)
    prompts_to_run = []
    for p in prompts:
        out_path = Path(output_dir) / p["prompt_id"] / "rollouts.jsonl"
        if out_path.exists():
            n_existing = sum(1 for _ in open(out_path))
            if n_existing >= n_samples:
                continue
        prompts_to_run.append(p)

    if not prompts_to_run:
        print("All prompts already completed. Nothing to do.")
        return

    print(f"Generating rollouts for {len(prompts_to_run)} prompts ({len(prompts) - len(prompts_to_run)} already done)")

    # Initialize vLLM
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
    )

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=1.0,
        top_k=-1,  # No top-k filtering
        max_tokens=max_new_tokens,
        n=n_samples,
    )

    # Process each prompt
    for p in prompts_to_run:
        prompt_id = p["prompt_id"]
        prompt_text = p["formatted_text"]  # Already formatted with chat template
        out_dir = Path(output_dir) / prompt_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "rollouts.jsonl"

        # Check how many we already have
        n_existing = 0
        if out_path.exists():
            n_existing = sum(1 for _ in open(out_path))
        n_needed = n_samples - n_existing

        if n_needed <= 0:
            continue

        print(f"  Prompt {prompt_id}: generating {n_needed} rollouts (have {n_existing})")

        # Generate
        params = SamplingParams(
            temperature=temperature,
            top_p=1.0,
            top_k=-1,
            max_tokens=max_new_tokens,
            n=n_needed,
        )
        outputs = llm.generate([prompt_text], params)

        # Save (append mode for resume safety)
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

        print(f"  Prompt {prompt_id}: done ({n_existing + n_needed} total)")
