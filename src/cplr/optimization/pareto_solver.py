from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ParetoSelectionResult:
    selected_model_idx: int
    scalarized_utility: float
    predicted_quality: float
    predicted_cost_usd: float
    predicted_latency_ms: float
    dual_multiplier: float


class PrimalDualParetoRouter:
    """
    Solves single-shot multi-objective LLM routing via Augmented Chebyshev scalarization
    coupled with an online Primal-Dual Lagrangian multiplier for budget adherence.
    """

    def __init__(
        self,
        weights: tuple[float, float, float] = (0.60, 0.25, 0.15),
        budget_per_query_usd: float = 0.004,
        dual_lr: float = 0.04,
        rho: float = 0.01,
    ) -> None:
        self.w_q, self.w_c, self.w_l = weights
        self.budget_per_query_usd = budget_per_query_usd
        self.dual_lr = dual_lr
        self.rho = rho
        self.lambda_budget: float = 0.0

    def select_model(
        self,
        pred_qualities: np.ndarray,
        pred_costs: np.ndarray,
        pred_latencies: np.ndarray,
        utopia_point: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ) -> ParetoSelectionResult:
        norm_c = pred_costs / (np.max(pred_costs) + 1e-12)
        norm_l = pred_latencies / (np.max(pred_latencies) + 1e-12)

        regret_q = np.abs(utopia_point[0] - pred_qualities)
        regret_c = np.abs(norm_c - utopia_point[1])
        regret_l = np.abs(norm_l - utopia_point[2])

        weighted_terms = np.stack(
            [self.w_q * regret_q, self.w_c * regret_c, self.w_l * regret_l],
            axis=-1,
        )
        chebyshev_loss = np.max(weighted_terms, axis=-1) + self.rho * np.sum(
            weighted_terms, axis=-1
        )
        lagrangian_objective = chebyshev_loss + self.lambda_budget * (
            pred_costs - self.budget_per_query_usd
        )

        best_idx = int(np.argmin(lagrangian_objective))
        return ParetoSelectionResult(
            selected_model_idx=best_idx,
            scalarized_utility=float(-lagrangian_objective[best_idx]),
            predicted_quality=float(pred_qualities[best_idx]),
            predicted_cost_usd=float(pred_costs[best_idx]),
            predicted_latency_ms=float(pred_latencies[best_idx]),
            dual_multiplier=float(self.lambda_budget),
        )

    def update_dual(self, realized_cost_usd: float) -> float:
        violation = realized_cost_usd - self.budget_per_query_usd
        self.lambda_budget = max(0.0, self.lambda_budget + self.dual_lr * violation)
        return self.lambda_budget
