from __future__ import annotations

import numpy as np


def compute_pareto_hypervolume(
    costs: np.ndarray,
    accuracies: np.ndarray,
    ref_point: tuple[float, float] = (1.0, 0.0),
) -> float:
    """Computes 2D dominated hypervolume for (cost, accuracy) trade-off frontiers."""
    order = np.argsort(costs)
    sorted_c = costs[order]
    sorted_a = accuracies[order]

    pareto_c: list[float] = []
    pareto_a: list[float] = []
    max_a_so_far = -np.inf

    for c, a in zip(sorted_c, sorted_a):
        if a > max_a_so_far and c <= ref_point[0] and a >= ref_point[1]:
            pareto_c.append(float(c))
            pareto_a.append(float(a))
            max_a_so_far = float(a)

    if not pareto_c:
        return 0.0

    hv = 0.0
    pareto_c.append(ref_point[0])
    for i in range(len(pareto_a)):
        width = pareto_c[i + 1] - pareto_c[i]
        height = pareto_a[i] - ref_point[1]
        hv += width * height
    return float(hv)


def paired_bootstrap_significance(
    baseline_scores: np.ndarray,
    router_scores: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Computes paired bootstrap mean gain, 95% CI, and empirical one-sided p-value."""
    rng = np.random.default_rng(seed)
    n = len(baseline_scores)
    diffs = router_scores - baseline_scores
    observed_diff = float(np.mean(diffs))

    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diffs[indices], axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    p_value = float(np.mean(boot_means <= 0.0))
    return {
        "mean_gain": observed_diff,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": p_value,
    }
