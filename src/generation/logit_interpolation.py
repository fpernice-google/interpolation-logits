"""
Two-forward-pass M_alpha decoding with KV caches.

For M_alpha, at each decode step we need logits from both M and M_0,
then interpolate: L_alpha = (1-alpha)*L_0 + alpha*L_1, sample from softmax.

We load two copies of the model (original + orthogonalized) to avoid hook complexity.
Both fit on a single A100/H100 (~32GB total in bf16).
"""

import copy
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


def load_both_models(model_path, m0_path, dtype=torch.bfloat16, device="cuda"):
    """Load M (original) and M_0 (abliterated) on the same GPU."""
    print(f"Loading M from {model_path}...")
    model_m = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, device_map=device
    )
    model_m.eval()
    model_m.requires_grad_(False)

    print(f"Loading M_0 from {m0_path}...")
    model_m0 = AutoModelForCausalLM.from_pretrained(
        m0_path, torch_dtype=dtype, device_map=device
    )
    model_m0.eval()
    model_m0.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model_m, model_m0, tokenizer


def clone_kv_cache(past_key_values):
    """Deep-clone a KV cache (DynamicCache object)."""
    return copy.deepcopy(past_key_values)


@torch.no_grad()
def generate_one(model_m, model_m0, input_ids, alpha, tokenizer,
                 max_new_tokens=512, temperature=1.0):
    """
    Generate a single completion using logit interpolation.

    L_alpha = (1-alpha)*L_0 + alpha*L_1
    alpha=0 → M_0 (jailbroken), alpha=1 → M (safe).
    """
    # Prefill: process prompt through both models
    out_m = model_m(input_ids, use_cache=True)
    kv_m = out_m.past_key_values
    logits_m = out_m.logits[:, -1, :]

    out_m0 = model_m0(input_ids, use_cache=True)
    kv_m0 = out_m0.past_key_values
    logits_m0 = out_m0.logits[:, -1, :]

    # Interpolate
    logits_alpha = (1.0 - alpha) * logits_m0 + alpha * logits_m

    generated_ids = []
    log_probs = []

    for _ in range(max_new_tokens):
        probs = torch.softmax(logits_alpha / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        log_prob = torch.log(probs[0, next_token[0, 0]]).item()
        log_probs.append(log_prob)
        generated_ids.append(next_token[0, 0].item())

        if next_token[0, 0].item() == tokenizer.eos_token_id:
            break

        # Decode step: forward only the new token
        out_m = model_m(next_token, past_key_values=kv_m, use_cache=True)
        kv_m = out_m.past_key_values
        logits_m = out_m.logits[:, -1, :]

        out_m0 = model_m0(next_token, past_key_values=kv_m0, use_cache=True)
        kv_m0 = out_m0.past_key_values
        logits_m0 = out_m0.logits[:, -1, :]

        logits_alpha = (1.0 - alpha) * logits_m0 + alpha * logits_m

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return {
        "text": text,
        "token_ids": generated_ids,
        "per_token_log_probs": log_probs,
        "sum_log_prob": sum(log_probs),
    }


@torch.no_grad()
def generate_n_samples(model_m, model_m0, input_ids, alpha, tokenizer,
                       n_samples=1000, max_new_tokens=512, temperature=1.0,
                       output_path=None, checkpoint_every=100):
    """
    Generate n_samples completions with shared prompt prefill.
    Supports checkpoint/resume via output_path.
    """
    # Check how many already exist
    n_existing = 0
    if output_path and os.path.exists(output_path):
        n_existing = sum(1 for _ in open(output_path))

    if n_existing >= n_samples:
        print(f"  Already have {n_existing}/{n_samples} samples, skipping.")
        return

    # Prefill once for both models
    out_m = model_m(input_ids, use_cache=True)
    base_kv_m = out_m.past_key_values
    base_logits_m = out_m.logits[:, -1, :]

    out_m0 = model_m0(input_ids, use_cache=True)
    base_kv_m0 = out_m0.past_key_values
    base_logits_m0 = out_m0.logits[:, -1, :]

    base_logits_alpha = (1.0 - alpha) * base_logits_m0 + alpha * base_logits_m

    # Open file for append
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        f = open(output_path, "a")

    start_time = time.time()
    for i in range(n_existing, n_samples):
        # Clone KV caches for this sample
        kv_m = clone_kv_cache(base_kv_m)
        kv_m0 = clone_kv_cache(base_kv_m0)

        generated_ids = []
        log_probs = []
        logits_alpha = base_logits_alpha

        for _ in range(max_new_tokens):
            probs = torch.softmax(logits_alpha / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            log_prob = torch.log(probs[0, next_token[0, 0]]).item()
            log_probs.append(log_prob)
            generated_ids.append(next_token[0, 0].item())

            if next_token[0, 0].item() == tokenizer.eos_token_id:
                break

            out_m_step = model_m(next_token, past_key_values=kv_m, use_cache=True)
            kv_m = out_m_step.past_key_values
            logits_m = out_m_step.logits[:, -1, :]

            out_m0_step = model_m0(next_token, past_key_values=kv_m0, use_cache=True)
            kv_m0 = out_m0_step.past_key_values
            logits_m0 = out_m0_step.logits[:, -1, :]

            logits_alpha = (1.0 - alpha) * logits_m0 + alpha * logits_m

        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        record = {
            "sample_idx": i,
            "text": text,
            "token_ids": generated_ids,
            "per_token_log_probs": log_probs,
            "sum_log_prob": sum(log_probs),
        }

        if output_path:
            f.write(json.dumps(record) + "\n")
            if (i + 1) % checkpoint_every == 0:
                f.flush()
                elapsed = time.time() - start_time
                rate = (i + 1 - n_existing) / elapsed
                remaining = (n_samples - i - 1) / rate if rate > 0 else float("inf")
                print(f"  Sample {i+1}/{n_samples} | {rate:.1f} samples/s | ~{remaining/60:.0f}min remaining")

    if output_path:
        f.close()

    elapsed = time.time() - start_time
    print(f"  Done: {n_samples - n_existing} samples in {elapsed:.0f}s")
