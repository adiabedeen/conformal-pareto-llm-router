from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from cplr.embeddings.query_encoder import QueryComplexityProfile
from cplr.schemas import ModelSpec


@dataclass(frozen=True)
class SurrogatePrediction:
    qualities: np.ndarray    # Shape: (K,)
    costs_usd: np.ndarray    # Shape: (K,)
    latencies_ms: np.ndarray # Shape: (K,)


def predict_model_metrics(
    models: list[ModelSpec],
    profile: QueryComplexityProfile,
    estimated_tokens: int,
) -> SurrogatePrediction:
    """
    Estimates per-model quality, cost, and latency given query difficulty.
    Larger/higher-tier models degrade less gracefully on high-difficulty prompts.
    """
    qualities = []
    costs = []
    latencies = []

    diff = profile.composite_difficulty
    for model in models:
        # Higher tier models have smaller difficulty penalty
        difficulty_sensitivity = max(0.05, 0.32 - 0.06 * (model.tier - 1))
        q = float(np.clip(model.baseline_quality - difficulty_sensitivity * diff, 0.05, 0.995))

        token_scale = estimated_tokens / 1000.0
        c = float(model.cost_per_1k_tokens * token_scale)
        lat = float(model.base_latency_ms * (0.75 + 0.65 * diff + 0.25 * token_scale))

        qualities.append(q)
        costs.append(c)
        latencies.append(lat)

    return SurrogatePrediction(
        qualities=np.asarray(qualities, dtype=np.float64),
        costs_usd=np.asarray(costs, dtype=np.float64),
        latencies_ms=np.asarray(latencies, dtype=np.float64),
    )
