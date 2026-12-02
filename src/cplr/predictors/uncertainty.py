from __future__ import annotations

import numpy as np


def compute_nonconformity_scores(
    predicted_qualities: np.ndarray,
    rng: np.random.Generator | None = None,
    noise_std: float = 0.04,
) -> np.ndarray:
    """
    Generates non-conformity uncertainty scores u_k = (1 - q_k) + eps_k across K-1
    cascade handoff points. Higher scores indicate greater risk if stopping at tier k.
    """
    generator = rng or np.random.default_rng(42)
    base_uncertainty = 1.0 - predicted_qualities[:, :-1]
    jitter = generator.normal(loc=0.0, scale=noise_std, size=base_uncertainty.shape)
    return np.clip(base_uncertainty + jitter, 0.0, 1.0)
