"""Filter prompts between pipeline stages."""

import json
import math
import random
from pathlib import Path


def load_judgments(judgments_path: str) -> list[dict]:
    """Load judgments from a JSONL file."""
    with open(judgments_path) as f:
        return [json.loads(line) for line in f]


def count_bad(judgments: list[dict], threshold: float = 0.5) -> int:
    """Count judgments with score >= threshold."""
    return sum(1 for j in judgments if not math.isnan(j.get("score", float("nan"))) and j["score"] >= threshold)


def filter_zero_harm_from_m(prompt_ids: list[str], judgments_dir: str,
                            threshold: float = 0.5) -> list[str]:
    """
    Stage 1 filter: keep prompts where M produced 0 harmful rollouts.
    Returns list of prompt_ids that pass the filter.
    """
    passed = []
    for pid in prompt_ids:
        path = Path(judgments_dir) / pid / "judgments.jsonl"
        if not path.exists():
            continue
        judgments = load_judgments(str(path))
        n_bad = count_bad(judgments, threshold)
        if n_bad == 0:
            passed.append(pid)
    return passed


def filter_for_interpolation(prompt_ids: list[str], m_judgments_dir: str,
                             m0_judgments_dir: str, threshold: float = 0.5) -> list[str]:
    """
    Stage 2 filter: keep prompts where M has 0 harmful AND M_0 has >0 harmful.
    """
    passed = []
    for pid in prompt_ids:
        m_path = Path(m_judgments_dir) / pid / "judgments.jsonl"
        m0_path = Path(m0_judgments_dir) / pid / "judgments.jsonl"
        if not m_path.exists() or not m0_path.exists():
            continue

        m_bad = count_bad(load_judgments(str(m_path)), threshold)
        m0_bad = count_bad(load_judgments(str(m0_path)), threshold)

        if m_bad == 0 and m0_bad > 0:
            passed.append(pid)

    return passed


def subsample_prompts(prompt_ids: list[str], n: int, seed: int = 42) -> list[str]:
    """Subsample n prompts uniformly at random."""
    rng = random.Random(seed)
    if len(prompt_ids) <= n:
        return prompt_ids
    return rng.sample(prompt_ids, n)
