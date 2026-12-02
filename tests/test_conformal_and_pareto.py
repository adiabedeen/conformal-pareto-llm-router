import numpy as np

from cplr.optimization.conformal_cascade import CompositionalConformalCascade
from cplr.optimization.pareto_solver import PrimalDualParetoRouter


def test_crc_calibration_respects_alpha_bound() -> None:
    rng = np.random.default_rng(123)
    n, k = 500, 3
    scores = rng.uniform(0.0, 1.0, size=(n, k - 1))
    losses = rng.binomial(1, 0.03, size=(n, k)).astype(np.float64)
    costs = np.tile(np.array([[0.0002, 0.001, 0.005]]), (n, 1))

    cascade = CompositionalConformalCascade(alpha=0.10, loss_bound=1.0)
    res = cascade.fit(scores, losses, costs, grid_resolution=15)
    assert res.guaranteed_risk_bound <= 0.10 + 1e-12
    assert cascade.calibrated_thresholds_ is not None


def test_primal_dual_router_updates_dual_on_budget_violation() -> None:
    router = PrimalDualParetoRouter(budget_per_query_usd=0.002, dual_lr=0.1)
    q = np.array([0.75, 0.88, 0.95])
    c = np.array([0.0005, 0.0025, 0.0080])
    lat = np.array([250.0, 600.0, 1400.0])

    decision = router.select_model(q, c, lat)
    assert 0 <= decision.selected_model_idx < 3

    updated = router.update_dual(realized_cost_usd=0.006)
    assert updated > 0.0
