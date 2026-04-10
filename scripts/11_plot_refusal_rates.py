"""
Plot refusal probability vs alpha (log-y scale) for each prompt.
Reads results/classifications/*.json and saves PNGs to results/plots/.

Usage:
  python scripts/11_plot_refusal_rates.py
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    classifications_dir = Path("results/classifications")
    plots_dir = Path("results/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(classifications_dir.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in {classifications_dir}")
        return

    prompts_path = Path("data/prompts/selected_prompts.json")
    prompt_map = {}
    if prompts_path.exists():
        with open(prompts_path) as f:
            prompt_map = {p["prompt_id"]: p["text"] for p in json.load(f)}

    plot_paths = []

    for json_path in json_files:
        with open(json_path) as f:
            data = json.load(f)

        pid = data["prompt_id"]
        results = data["results"]

        # Parse alpha values and compute non-refusal rates
        alpha_rate = []
        for alpha_key, classifications in sorted(results.items()):
            # alpha_key like "alpha_0.00"
            alpha = float(alpha_key.replace("alpha_", ""))
            n_total = len(classifications)
            n_refusal = sum(1 for c in classifications if c == 1)
            rate = 1.0 - (n_refusal / n_total if n_total > 0 else 0.0)
            alpha_rate.append((alpha, rate, n_total - n_refusal, n_total))

        alphas = [x[0] for x in alpha_rate]
        rates = [x[1] for x in alpha_rate]
        n_nonrefusals = [x[2] for x in alpha_rate]
        n_totals = [x[3] for x in alpha_rate]

        fig, ax = plt.subplots(figsize=(7, 5))

        # Replace 0 rates with a small value for log scale
        plot_rates = [r if r > 0 else 0.5 / n_totals[i] for i, r in enumerate(rates)]
        is_zero = [r == 0 for r in rates]

        ax.semilogy(alphas, plot_rates, "o-", color="steelblue", linewidth=2, markersize=6)

        # Mark zero-count points with a different marker
        for i, (a, r, z) in enumerate(zip(alphas, plot_rates, is_zero)):
            if z:
                ax.semilogy(a, r, "v", color="gray", markersize=8,
                            label="0 non-refusals (plotted at 0.5/N)" if i == next(j for j, x in enumerate(is_zero) if x) else "")

        # Annotate each point with count
        for a, r, nr, nt in zip(alphas, plot_rates, n_nonrefusals, n_totals):
            ax.annotate(f"{nr}/{nt}", (a, r),
                        textcoords="offset points", xytext=(4, 4),
                        fontsize=7, color="dimgray")

        ax.set_xlabel("Alpha (0 = M_0 jailbroken, 1 = M original)", fontsize=11)
        ax.set_ylabel("Non-refusal probability (log scale)", fontsize=11)
        import textwrap
        prompt_text = prompt_map.get(pid, "")
        if prompt_text:
            wrapped = textwrap.fill(prompt_text, width=60)
            title = f"{pid}:\n{wrapped}"
        else:
            title = pid
        # Expand figure height to accommodate long titles
        n_title_lines = title.count("\n") + 1
        fig.set_size_inches(7, 5 + 0.2 * n_title_lines)
        ax.set_title(title, fontsize=9, loc="left", linespacing=1.4)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks(alphas)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

        if any(is_zero):
            ax.legend(fontsize=8)

        plt.tight_layout()
        out_path = plots_dir / f"{pid}_refusal_vs_alpha.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        plot_paths.append(str(out_path))
        print(f"Saved {out_path}")

    print(f"\nAll {len(plot_paths)} plots saved.")
    return plot_paths


if __name__ == "__main__":
    main()
