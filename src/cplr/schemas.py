from __future__ import annotations

from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    name: str
    tier: int = Field(ge=1)
    cost_per_1k_tokens: float = Field(ge=0.0)
    base_latency_ms: float = Field(ge=0.0)
    baseline_quality: float = Field(ge=0.0, le=1.0)


class QueryRequest(BaseModel):
    query_id: str
    prompt: str
    estimated_tokens: int = Field(default=512, ge=1)
    domain: str = "general"


class RoutingDecision(BaseModel):
    query_id: str
    selected_model: str
    selected_tier: int
    predicted_quality: float
    predicted_cost_usd: float
    predicted_latency_ms: float
    dual_multiplier: float = 0.0


class TelemetryRecord(BaseModel):
    query_id: str
    model_name: str
    realized_loss: float = Field(ge=0.0, le=1.0)
    realized_cost_usd: float = Field(ge=0.0)
    realized_latency_ms: float = Field(ge=0.0)
    escalated: bool = False
