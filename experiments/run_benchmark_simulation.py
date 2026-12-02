from __future__ import annotations

import numpy as np

from cplr.evaluation.metrics import compute_pareto_hypervolume, paired_bootstrap_significance
from cplr.optimization.conformal_cascade import CompositionalConformalCascade
from cplr.predictors.uncertainty import compute_nonconformity_scores


def generate_synthetic_workload(
    n_samples: int,
    n_tiers: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    difficulty = rng.beta(2.0, 2.5, size=(n_samples, 1))
    tier_base_loss = np.linspace(0.32, 0.03, n_tiers)[None, :]
    tier_sensitivity = np.linspace(0.35, 0.05, n_tiers)[None, :]

    probs = np.clip(tier_base_loss + tier_sensitivity * difficulty, 0.005, 0.95)
    losses = rng.binomial(1, probs).astype(np.float64)

    tier_unit_costs = np.array([0.00015, 0.0009, 0.0045, 0.0120])[:n_tiers]
    token_scale = rng.uniform(0.3, 1.8, size=(n_samples, 1))
    costs = token_scale * tier_unit_costs[None, :]
    return losses, costs, difficulty


def main() -> None:
    cal_losses, cal_costs, cal_diff = generate_synthetic_workload(1200, seed=101)
    test_losses, test_costs, test_diff = generate_synthetic_workload(2000, seed=202)

    rng = np.random.default_rng(7)
    cal_scores = compute_nonconformity_scores(1.0 - cal_losses, rng=rng)
    test_scores = compute_nonconformity_scores(1.0 - test_losses, rng=rng)

    cascade = CompositionalConformalCascade(alpha=0.05, loss_bound=1.0)
    cal_res = cascade.fit(cal_scores, cal_losses, cal_costs, grid_resolution=25)

    test_losses_out, test_costs_out, _ = cascade.simulate_cascade(
        test_scores, test_losses, test_costs, cal_res.thresholds
    )
    oracle_costs_out = test_costs[:, -1]

    hv = compute_pareto_hypervolume(
        costs=np.array([np.mean(test_costs_out), np.mean(oracle_costs_out)]),
        accuracies=np.array([1.0 - np.mean(test_losses_out), 1.0 - np.mean(test_losses[:, -1])]),
        ref_point=(float(np.max(oracle_costs_out)) * 1.1, 0.0),
    )
    sig = paired_bootstrap_significance(oracle_costs_out, test_costs_out)

    print(f"Calibrated CRC bound: {cal_res.guaranteed_risk_bound:.4f} (alpha=0.05)")
    print(f"Test empirical risk:  {np.mean(test_losses_out):.4f}")
    print(f"Mean cost (CPLR):     ${np.mean(test_costs_out):.6f}")
    print(f"Mean cost (Oracle):   ${np.mean(oracle_costs_out):.6f}")
    print(f"Dominated HV:         {hv:.6f}")
    print(f"Bootstrap cost diff:  {sig}")


if __name__ == "__main__":
    main()
