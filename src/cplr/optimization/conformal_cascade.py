from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CalibrationResult:
    thresholds: np.ndarray
    empirical_risk: float
    guaranteed_risk_bound: float
    expected_cost: float
    escalation_rates: np.ndarray


class CompositionalConformalCascade:
    """
    Calibrates multi-tier LLM cascade deferral thresholds using Conformal Risk Control (CRC).
    Guarantees finite-sample expected loss <= alpha under exchangeability.
    """

    def __init__(self, alpha: float = 0.05, loss_bound: float = 1.0) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"Risk tolerance alpha must be in (0, 1), got {alpha}")
        if loss_bound <= 0.0:
            raise ValueError(f"loss_bound must be > 0, got {loss_bound}")
        self.alpha = alpha
        self.loss_bound = loss_bound
        self.calibrated_thresholds_: np.ndarray | None = None

    def simulate_cascade(
        self,
        non_conformity_scores: np.ndarray,
        tier_losses: np.ndarray,
        tier_costs: np.ndarray,
        thresholds: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulates sequential deferral across K tiers for a given threshold vector."""
        n_samples, n_tiers = tier_losses.shape
        final_losses = np.zeros(n_samples, dtype=np.float64)
        total_costs = np.zeros(n_samples, dtype=np.float64)
        escalations = np.zeros(n_tiers - 1, dtype=np.float64)

        active_mask = np.ones(n_samples, dtype=bool)
        for k in range(n_tiers - 1):
            total_costs[active_mask] += tier_costs[active_mask, k]
            accept_mask = active_mask & (non_conformity_scores[:, k] <= thresholds[k])
            final_losses[accept_mask] = tier_losses[accept_mask, k]

            active_mask = active_mask & (~accept_mask)
            escalations[k] = float(np.mean(active_mask))

        total_costs[active_mask] += tier_costs[active_mask, -1]
        final_losses[active_mask] = tier_losses[active_mask, -1]
        return final_losses, total_costs, escalations

    def fit(
        self,
        non_conformity_scores: np.ndarray,
        tier_losses: np.ndarray,
        tier_costs: np.ndarray,
        grid_resolution: int = 40,
    ) -> CalibrationResult:
        """
        Finds cost-optimal threshold vector tau* satisfying the CRC finite-sample bound:
        (n / (n + 1)) * R_hat(tau) + (B / (n + 1)) <= alpha
        """
        n_samples, n_tiers = tier_losses.shape
        if n_tiers < 2:
            raise ValueError("Cascade requires at least 2 model tiers.")

        grids = [
            np.quantile(non_conformity_scores[:, k], np.linspace(0.0, 1.0, grid_resolution))
            for k in range(n_tiers - 1)
        ]

        best_cost = float("inf")
        best_result: CalibrationResult | None = None

        mesh = np.meshgrid(*grids, indexing="ij")
        candidate_vectors = np.stack([m.ravel() for m in mesh], axis=-1)

        for tau in candidate_vectors:
            losses, costs, esc_rates = self.simulate_cascade(
                non_conformity_scores, tier_losses, tier_costs, tau
            )
            emp_risk = float(np.mean(losses))
            crc_upper_bound = (n_samples / (n_samples + 1.0)) * emp_risk + (
                self.loss_bound / (n_samples + 1.0)
            )

            if crc_upper_bound <= self.alpha:
                mean_cost = float(np.mean(costs))
                if mean_cost < best_cost:
                    best_cost = mean_cost
                    best_result = CalibrationResult(
                        thresholds=tau.copy(),
                        empirical_risk=emp_risk,
                        guaranteed_risk_bound=crc_upper_bound,
                        expected_cost=mean_cost,
                        escalation_rates=esc_rates,
                    )

        if best_result is None:
            # Always escalate to strongest model if no threshold meets alpha on calibration set
            max_tau = np.full(n_tiers - 1, -np.inf, dtype=np.float64)
            losses, costs, esc_rates = self.simulate_cascade(
                non_conformity_scores, tier_losses, tier_costs, max_tau
            )
            emp_risk = float(np.mean(losses))
            best_result = CalibrationResult(
                thresholds=max_tau,
                empirical_risk=emp_risk,
                guaranteed_risk_bound=(n_samples / (n_samples + 1.0)) * emp_risk
                + (self.loss_bound / (n_samples + 1.0)),
                expected_cost=float(np.mean(costs)),
                escalation_rates=esc_rates,
            )

        self.calibrated_thresholds_ = best_result.thresholds
        return best_result
