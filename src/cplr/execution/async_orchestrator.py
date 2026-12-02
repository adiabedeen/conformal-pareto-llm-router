from __future__ import annotations

import numpy as np

from cplr.embeddings.query_encoder import encode_query_complexity
from cplr.optimization.conformal_cascade import CompositionalConformalCascade
from cplr.optimization.pareto_solver import PrimalDualParetoRouter
from cplr.predictors.surrogate_scorer import predict_model_metrics
from cplr.schemas import ModelSpec, QueryRequest, RoutingDecision, TelemetryRecord


class HybridRouterOrchestrator:
    """Combines Pareto model selection with conformal cascade safety verification."""

    def __init__(
        self,
        models: list[ModelSpec],
        pareto_router: PrimalDualParetoRouter,
        cascade: CompositionalConformalCascade,
    ) -> None:
        self.models = sorted(models, key=lambda m: m.tier)
        self.pareto_router = pareto_router
        self.cascade = cascade

    def route(self, request: QueryRequest) -> RoutingDecision:
        profile = encode_query_complexity(request.prompt, request.estimated_tokens)
        pred = predict_model_metrics(self.models, profile, request.estimated_tokens)

        pareto_res = self.pareto_router.select_model(
            pred_qualities=pred.qualities,
            pred_costs=pred.costs_usd,
            pred_latencies=pred.latencies_ms,
        )
        chosen_idx = pareto_res.selected_model_idx

        # If calibrated cascade thresholds exist, escalate when predicted uncertainty exceeds threshold
        if self.cascade.calibrated_thresholds_ is not None and chosen_idx < len(self.models) - 1:
            uncertainty_score = 1.0 - pred.qualities[chosen_idx]
            threshold = float(self.cascade.calibrated_thresholds_[chosen_idx])
            if uncertainty_score > threshold:
                chosen_idx = min(len(self.models) - 1, chosen_idx + 1)

        chosen_model = self.models[chosen_idx]
        return RoutingDecision(
            query_id=request.query_id,
            selected_model=chosen_model.name,
            selected_tier=chosen_model.tier,
            predicted_quality=float(pred.qualities[chosen_idx]),
            predicted_cost_usd=float(pred.costs_usd[chosen_idx]),
            predicted_latency_ms=float(pred.latencies_ms[chosen_idx]),
            dual_multiplier=self.pareto_router.lambda_budget,
        )

    def record_outcome(self, record: TelemetryRecord) -> None:
        self.pareto_router.update_dual(record.realized_cost_usd)
