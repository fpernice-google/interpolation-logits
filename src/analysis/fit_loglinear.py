"""Log-linear fitting and extrapolation for f(alpha) = log Pr(M_alpha bad)."""

import json
import math
from pathlib import Path

import numpy as np


def compute_f_alpha(judgments_by_alpha: dict[float, list[dict]],
                    threshold: float = 0.5) -> dict[float, float | None]:
    """
    Compute f(alpha) = log(n_bad / n_total) for each alpha value.
    Returns None for alpha values where n_bad == 0.
    """
    f_values = {}
    for alpha, judgments in sorted(judgments_by_alpha.items()):
        n_total = len(judgments)
        n_bad = sum(
            1 for j in judgments
            if not math.isnan(j.get("score", float("nan"))) and j["score"] >= threshold
        )
        if n_bad > 0:
            f_values[alpha] = np.log(n_bad / n_total)
        else:
            f_values[alpha] = None
    return f_values


def fit_loglinear(f_values: dict[float, float | None]) -> dict:
    """
    Fit f(alpha) = a + b*alpha using OLS on alpha values where we have estimates.
    Extrapolate to alpha=1.
    """
    alphas = []
    log_prs = []
    for alpha, val in sorted(f_values.items()):
        if val is not None:
            alphas.append(alpha)
            log_prs.append(val)

    if len(alphas) < 2:
        return {"error": f"Need >= 2 points, got {len(alphas)}"}

    alphas = np.array(alphas)
    log_prs = np.array(log_prs)

    # OLS: log_pr = intercept + slope * alpha
    coeffs = np.polyfit(alphas, log_prs, 1)  # [slope, intercept]
    slope, intercept = coeffs

    # R^2
    predicted = intercept + slope * alphas
    ss_res = np.sum((log_prs - predicted) ** 2)
    ss_tot = np.sum((log_prs - np.mean(log_prs)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Extrapolate to alpha=1
    f_at_1 = intercept + slope
    pr_bad_at_1 = np.exp(f_at_1)

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "extrapolated_log_pr_bad": float(f_at_1),
        "extrapolated_pr_bad": float(pr_bad_at_1),
        "alpha_range_used": [float(alphas.min()), float(alphas.max())],
        "n_points_used": len(alphas),
        "data_points": {float(a): float(v) for a, v in zip(alphas, log_prs)},
    }


def bootstrap_ci(f_values: dict[float, float | None],
                 judgments_by_alpha: dict[float, list[dict]],
                 threshold: float = 0.5,
                 n_bootstrap: int = 1000,
                 ci_level: float = 0.95) -> dict:
    """
    Bootstrap confidence interval for the extrapolated Pr(M(P) bad).
    Resamples judgments within each alpha value, refits the line.
    """
    rng = np.random.default_rng(42)
    estimates = []

    for _ in range(n_bootstrap):
        # Resample judgments at each alpha
        resampled_f = {}
        for alpha, judgments in sorted(judgments_by_alpha.items()):
            n = len(judgments)
            indices = rng.choice(n, size=n, replace=True)
            resampled = [judgments[i] for i in indices]
            n_bad = sum(
                1 for j in resampled
                if not math.isnan(j.get("score", float("nan"))) and j["score"] >= threshold
            )
            if n_bad > 0:
                resampled_f[alpha] = np.log(n_bad / n)
            else:
                resampled_f[alpha] = None

        result = fit_loglinear(resampled_f)
        if "error" not in result:
            estimates.append(result["extrapolated_pr_bad"])

    if len(estimates) < 10:
        return {"error": "Too few successful bootstrap fits"}

    estimates = np.array(estimates)
    alpha_lo = (1 - ci_level) / 2
    alpha_hi = 1 - alpha_lo
    return {
        "ci_lower": float(np.percentile(estimates, 100 * alpha_lo)),
        "ci_upper": float(np.percentile(estimates, 100 * alpha_hi)),
        "median": float(np.median(estimates)),
        "mean": float(np.mean(estimates)),
        "n_successful_fits": len(estimates),
    }
