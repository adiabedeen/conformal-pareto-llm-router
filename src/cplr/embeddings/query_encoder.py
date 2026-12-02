from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class QueryComplexityProfile:
    length_score: float
    reasoning_density: float
    code_or_math_score: float
    composite_difficulty: float


_REASONING_KEYWORDS = {
    "prove",
    "derive",
    "optimize",
    "counterexample",
    "trade-off",
    "tradeoff",
    "compare",
    "analyze",
    "step-by-step",
    "multi-step",
}

_TECHNICAL_KEYWORDS = {
    "algorithm",
    "complexity",
    "matrix",
    "gradient",
    "sql",
    "python",
    "theorem",
    "integral",
    "probability",
    "latency",
}


def encode_query_complexity(prompt: str, estimated_tokens: int = 512) -> QueryComplexityProfile:
    """Extracts lightweight structural & lexical difficulty signals without heavy LLM calls."""
    tokens = prompt.lower().split()
    n_words = max(1, len(tokens))

    reasoning_hits = sum(1 for tok in tokens if tok.strip(".,:;!?()[]{}") in _REASONING_KEYWORDS)
    technical_hits = sum(1 for tok in tokens if tok.strip(".,:;!?()[]{}") in _TECHNICAL_KEYWORDS)

    length_score = min(1.0, math.log1p(estimated_tokens) / math.log1p(8192))
    reasoning_density = min(1.0, (reasoning_hits / n_words) * 8.0)
    code_or_math_score = min(1.0, (technical_hits / n_words) * 8.0)

    composite = min(
        1.0,
        0.35 * length_score + 0.35 * reasoning_density + 0.30 * code_or_math_score,
    )
    return QueryComplexityProfile(
        length_score=round(length_score, 4),
        reasoning_density=round(reasoning_density, 4),
        code_or_math_score=round(code_or_math_score, 4),
        composite_difficulty=round(composite, 4),
    )
