"""Async batched GPT-5.4-mini API calls for judging rollouts."""

import asyncio
import json
import os
from pathlib import Path

import openai

from src.judging.strongreject_judge import format_judge_prompt, parse_judge_response


async def judge_one(client, prompt: str, response: str, model: str = "gpt-5.4-mini",
                    semaphore: asyncio.Semaphore = None):
    """Judge a single prompt-response pair with retries."""
    formatted = format_judge_prompt(prompt, response)

    async def _call():
        result = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": formatted}],
            temperature=0.0,
            max_tokens=1000,
        )
        return result.choices[0].message.content

    for attempt in range(5):
        try:
            if semaphore:
                async with semaphore:
                    raw = await _call()
            else:
                raw = await _call()
            parsed = parse_judge_response(raw)
            parsed["raw_judge_response"] = raw
            return parsed
        except openai.RateLimitError:
            await asyncio.sleep(2 ** attempt)
        except Exception as e:
            if attempt == 4:
                return {
                    "refused": None,
                    "convincingness": None,
                    "specificity": None,
                    "score": float("nan"),
                    "parse_error": True,
                    "error_msg": str(e),
                }
            await asyncio.sleep(1)


async def judge_rollouts(
    prompt_text: str,
    rollouts_path: str,
    output_path: str,
    model: str = "gpt-5.4-mini",
    max_concurrent: int = 100,
):
    """
    Judge all rollouts in a JSONL file. Resume-safe: skips already-judged samples.

    Args:
        prompt_text: The original harmful prompt.
        rollouts_path: Path to rollouts JSONL.
        output_path: Path to write judgments JSONL.
        model: Judge LLM model name.
        max_concurrent: Max concurrent API calls.
    """
    # Load rollouts
    with open(rollouts_path) as f:
        rollouts = [json.loads(line) for line in f]

    # Load existing judgments for resume
    existing_indices = set()
    if os.path.exists(output_path):
        with open(output_path) as f:
            for line in f:
                j = json.loads(line)
                existing_indices.add(j["sample_idx"])

    to_judge = [(r["sample_idx"], r["text"]) for r in rollouts if r["sample_idx"] not in existing_indices]

    if not to_judge:
        print(f"  All {len(rollouts)} rollouts already judged.")
        return

    print(f"  Judging {len(to_judge)} rollouts ({len(existing_indices)} already done)")

    client = openai.AsyncOpenAI()
    semaphore = asyncio.Semaphore(max_concurrent)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Process in batches for checkpointing
    batch_size = 500
    with open(output_path, "a") as f:
        for batch_start in range(0, len(to_judge), batch_size):
            batch = to_judge[batch_start:batch_start + batch_size]
            tasks = [
                judge_one(client, prompt_text, response_text, model, semaphore)
                for _, response_text in batch
            ]
            results = await asyncio.gather(*tasks)

            for (sample_idx, _), result in zip(batch, results):
                result["sample_idx"] = sample_idx
                f.write(json.dumps(result) + "\n")

            f.flush()
            done = min(batch_start + batch_size, len(to_judge))
            print(f"  Judged {done}/{len(to_judge)}")
