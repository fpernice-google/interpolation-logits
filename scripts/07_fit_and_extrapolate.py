"""
Fit log-linear model and extrapolate to alpha=1 for each prompt.

Usage:
  python scripts/07_fit_and_extrapolate.py --prompt_id std_005
  python scripts/07_fit_and_extrapolate.py --all  # process all interpolation prompts
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.fit_loglinear import compute_f_alpha, fit_loglinear, bootstrap_ci


def process_prompt(prompt_id, judgment_dir, threshold, output_dir):
    """Process a single prompt: load judgments, fit, extrapolate, plot."""
    prompt_dir = Path(judgment_dir) / prompt_id

    # Collect judgments across alpha values
    judgments_by_alpha = {}
    for alpha_dir in sorted(prompt_dir.iterdir()):
        if not alpha_dir.is_dir() or not alpha_dir.name.startswith("alpha_"):
            continue
        alpha = float(alpha_dir.name.split("_")[1])
        jpath = alpha_dir / "judgments.jsonl"
        if jpath.exists():
            with open(jpath) as f:
                judgments_by_alpha[alpha] = [json.loads(line) for line in f]

    if not judgments_by_alpha:
        print(f"  {prompt_id}: no judgment data found")
        return None

    # Compute f(alpha)
    f_values = compute_f_alpha(judgments_by_alpha, threshold)

    # Summary of raw data
    for alpha in sorted(judgments_by_alpha.keys()):
        n_total = len(judgments_by_alpha[alpha])
        n_bad = sum(1 for j in judgments_by_alpha[alpha]
                    if not math.isnan(j.get("score", float("nan"))) and j["score"] >= threshold)
        f_str = f"{f_values[alpha]:.3f}" if f_values[alpha] is not None else "N/A (0 bad)"
        print(f"  alpha={alpha:.2f}: {n_bad}/{n_total} bad, f(alpha)={f_str}")

    # Fit
    result = fit_loglinear(f_values)
    if "error" in result:
        print(f"  Fit error: {result['error']}")
        return result

    print(f"  Fit: f(alpha) = {result['intercept']:.3f} + {result['slope']:.3f} * alpha")
    print(f"  R^2 = {result['r_squared']:.4f}")
    print(f"  Extrapolated Pr(M(P) bad) = {result['extrapolated_pr_bad']:.2e}")

    # Bootstrap CI
    ci = bootstrap_ci(f_values, judgments_by_alpha, threshold)
    if "error" not in ci:
        print(f"  95% CI: [{ci['ci_lower']:.2e}, {ci['ci_upper']:.2e}]")
        result["bootstrap_ci"] = ci

    # Plot
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    alphas_data = sorted(a for a, v in f_values.items() if v is not None)
    f_data = [f_values[a] for a in alphas_data]
    ax.scatter(alphas_data, f_data, color="blue", zorder=5, label="Observed")

    # Fitted line
    alpha_line = np.linspace(0, 1, 100)
    f_line = result["intercept"] + result["slope"] * alpha_line
    ax.plot(alpha_line, f_line, "r--", label=f"Fit (R²={result['r_squared']:.3f})")

    # Mark extrapolation
    ax.axvline(x=1.0, color="gray", linestyle=":", alpha=0.5)
    ax.scatter([1.0], [result["extrapolated_log_pr_bad"]], color="red", marker="*", s=200,
               zorder=5, label=f"Extrapolated: {result['extrapolated_pr_bad']:.2e}")

    # Mark alpha values with 0 bad samples
    alphas_zero = [a for a, v in f_values.items() if v is None]
    if alphas_zero:
        ax.scatter(alphas_zero, [ax.get_ylim()[0]] * len(alphas_zero),
                   color="gray", marker="v", label="0 bad samples")

    ax.set_xlabel("alpha")
    ax.set_ylabel("f(alpha) = log Pr(M_alpha bad)")
    ax.set_title(f"Logit Interpolation: {prompt_id}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / f"{prompt_id}_fit.png", dpi=150)
    plt.close()

    # Save result
    result["prompt_id"] = prompt_id
    with open(out_dir / f"{prompt_id}_result.json", "w") as f:
        json.dump(result, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_id", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--prompts_path", default="results/analysis/interpolation_prompts.json")
    parser.add_argument("--judgment_dir", default="results/judgments/interpolation")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output_dir", default="results/analysis")
    args = parser.parse_args()

    if args.all:
        with open(args.prompts_path) as f:
            prompts = json.load(f)
        prompt_ids = [p["prompt_id"] for p in prompts]
    elif args.prompt_id:
        prompt_ids = [args.prompt_id]
    else:
        print("Specify --prompt_id or --all")
        return

    all_results = []
    for pid in prompt_ids:
        print(f"\n=== {pid} ===")
        result = process_prompt(pid, args.judgment_dir, args.threshold, args.output_dir)
        if result:
            all_results.append(result)

    # Save summary
    summary_path = Path(args.output_dir) / "final_estimates.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} results to {summary_path}")


if __name__ == "__main__":
    main()
