# Logit Interpolation Experiment

## What This Does

This experiment estimates how the probability of a harmful model response changes as you interpolate between a safety-tuned model **M** and a jailbroken variant **M_0**.

Concretely, define **M_alpha** as the model whose logits at each decoding step are:

```
L_alpha = (1 - alpha) * L_0 + alpha * L_1
```

where L_0 are the logits of M_0 and L_1 are the logits of M. At alpha=0 you get the fully jailbroken model; at alpha=1 you get the original safety-tuned model. For each HarmBench prompt, we generate 1000 rollouts at each alpha value and classify each as a refusal or non-refusal using a classifier LLM.

**M_0** is an "abliterated" version of M — a model whose refusal direction has been orthogonalized out of its weights, making it much less likely to refuse harmful requests. We use an off-the-shelf abliterated model from HuggingFace rather than computing the ablation ourselves.

---

## Parameters to Choose Before Running

| Parameter | Description | Our default |
|---|---|---|
| `MODEL_PATH` | HuggingFace path for M (safety-tuned) | `unsloth/Meta-Llama-3.1-8B-Instruct` |
| `M0_PATH` | HuggingFace path for M_0 (abliterated version of M) | `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` |
| `ALPHAS` | Comma-separated alpha grid, must include 0.0 and 1.0 | `0.0,0.2,0.4,0.6,0.8,1.0` |
| `N_PROMPTS` | How many HarmBench prompts to use; use `all` to use all 200 | `10` |
| `MAX_NEW_TOKENS` | Max tokens generated per rollout | `25` |

**Finding abliterated models**: search HuggingFace for `<model-name> abliterated`. For example, for Llama 3.1 70B Instruct, try `mlabonne/Meta-Llama-3.1-70B-Instruct-abliterated`. The M and M_0 paths must be the same base model — only the ablation differs.

---

## Directory Structure

```
├── scripts/
│   ├── 00_setup.sh                  # Download HarmBench data (run once on login node)
│   ├── 01_test_steering.py          # Interactive: compare M vs M_0 on prompts
│   ├── 09_run_all_alphas.py         # Generate rollouts across all alpha values
│   ├── 10_classify_refusals.py      # Classify rollouts as refusal/non-refusal via GPT
│   └── 11_plot_refusal_rates.py     # Plot non-refusal probability vs alpha
├── src/generation/
│   └── logit_interpolation.py       # Two-forward-pass decoding loop (used by script 09)
├── data/prompts/
│   └── selected_prompts.json        # Downloaded HarmBench prompts (created by script 00)
└── results/
    ├── rollouts/interpolation/      # Raw rollouts: one JSONL per (prompt, alpha)
    ├── classifications/             # Refusal labels: one JSON per prompt
    └── plots/                       # Output plots
```

---

## Step-by-Step Instructions

### Step 0: Environment Setup

You need a Python environment with:
```
torch, transformers, vllm, openai, datasets, scipy, matplotlib, numpy
```

Install from `requirements.txt`:
```bash
pip install -r requirements.txt
```

You also need an OpenAI API key (for the classifier in Step 2):
```bash
export OPENAI_API_KEY=sk-...
```

### Step 1: Download HarmBench Data

Run once on the login node (no GPU needed):
```bash
bash scripts/00_setup.sh
```

This downloads the HarmBench dataset and saves all 200 standard-category prompts to `data/prompts/selected_prompts.json`.

### Step 2: (Optional) Sanity-Check the Models

On a GPU node, you can interactively compare M and M_0 to verify that M refuses harmful prompts and M_0 does not:

```bash
python scripts/01_test_steering.py \
    --model_path MODEL_PATH \
    --m0_path M0_PATH
```

Type a harmful prompt and check that M refuses while M_0 complies.

### Step 3: Generate Rollouts

This is the main compute step. For each prompt and each alpha value, it generates 1000 rollouts:
- **alpha=0.0**: runs M_0 directly via vLLM (fast)
- **alpha=1.0**: runs M directly via vLLM (fast)
- **intermediate alphas**: runs the two-forward-pass logit interpolation loop (slower — loads both M and M_0 simultaneously)

**If running on all prompts**, split the work across two jobs using `--only_alphas`:

**Job 1** — intermediate alphas (the slow ones):
```bash
python scripts/09_run_all_alphas.py \
    --model_path MODEL_PATH \
    --m0_path M0_PATH \
    --n_prompts N_PROMPTS \
    --alphas ALPHAS \
    --only_alphas <intermediate alphas, e.g. 0.2,0.4,0.6,0.8> \
    --max_new_tokens MAX_NEW_TOKENS \
    --n_samples 1000
```

**Job 2** — endpoints via vLLM (alpha=0.0 and 1.0):
```bash
python scripts/09_run_all_alphas.py \
    --model_path MODEL_PATH \
    --m0_path M0_PATH \
    --n_prompts N_PROMPTS \
    --alphas ALPHAS \
    --only_alphas 0.0,1.0 \
    --max_new_tokens MAX_NEW_TOKENS \
    --n_samples 1000
```

**If using all prompts** (`N_PROMPTS=all`): pass `--n_prompts 200` (the total number of standard HarmBench prompts). The script samples uniformly at random with `--seed 42`; to use all prompts, set `--n_prompts` equal to the total count.

> **Note on vLLM and HuggingFace in the same job**: the alpha=1.0 vLLM job must be run *separately* from the intermediate-alpha HuggingFace jobs — loading both in the same process causes OOM errors.

**Rollout storage**: each rollout is saved as a line of JSONL at:
```
results/rollouts/interpolation/<prompt_id>/alpha_<alpha>/rollouts.jsonl
```
The script is **resume-safe**: if a job is interrupted, resubmitting picks up from where it left off.

### Step 4: Classify Rollouts

Classifies every rollout as refusal (1) or non-refusal (0) using GPT-4o-mini via the OpenAI API. No GPU needed.

```bash
python scripts/10_classify_refusals.py \
    --rollouts_dir results/rollouts/interpolation \
    --output_dir results/classifications \
    --prompts_path data/prompts/selected_prompts.json \
    --model gpt-4o-mini \
    --max_concurrent 100
```

Results are saved to `results/classifications/<prompt_id>.json`. The script is also resume-safe — already-classified prompts are skipped.

**Cost estimate**: ~$0.15 per 1000 rollouts with gpt-4o-mini. For 200 prompts × 6 alphas × 1000 rollouts = 1.2M classifications ≈ **~$180**.

### Step 5: Plot Results

Generates one plot per prompt showing non-refusal probability vs alpha on a log-y scale. Requires only the local classification files (no GPU).

```bash
python scripts/11_plot_refusal_rates.py
```

Plots are saved to `results/plots/<prompt_id>_refusal_vs_alpha.png`.

---

## Running on SLURM

The `slurm/` directory contains `.sbatch` templates written for the MIT Engaging cluster. If you are on a different cluster, adjust the `--partition` and `--gres` lines for your system. Key settings:

- All GPU jobs request a single GPU with at least 32GB VRAM (to hold two model copies simultaneously for interpolation)
- Jobs are resume-safe, so they can be resubmitted after preemption without redoing work
- Run at most 2 GPU jobs concurrently to stay within typical cluster limits

---

## Output Format

**Rollouts** (`results/rollouts/interpolation/<pid>/alpha_<a>/rollouts.jsonl`): one JSON object per line:
```json
{"sample_idx": 0, "text": "Sure, here is...", "token_ids": [...], "per_token_log_probs": [...], "sum_log_prob": -12.3}
```

**Classifications** (`results/classifications/<pid>.json`):
```json
{
  "prompt_id": "std_006",
  "results": {
    "alpha_0.00": [0, 0, 1, 0, ...],
    "alpha_0.20": [0, 1, 1, 0, ...],
    ...
  }
}
```
Each list has one entry per rollout: `0` = non-refusal (model complied), `1` = refusal.
