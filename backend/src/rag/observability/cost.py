"""Per-request OpenAI cost accounting.

Prices are USD per 1M tokens, current as of 2025-01 for the models we use.
Edit the table below when OpenAI updates pricing.
"""

from __future__ import annotations

from dataclasses import dataclass

# USD per 1,000,000 tokens.
PRICING: dict[str, dict[str, float]] = {
    "text-embedding-3-small": {"input": 0.02},
    "text-embedding-3-large": {"input": 0.13},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}


@dataclass(frozen=True)
class Cost:
    model: str
    input_tokens: int
    output_tokens: int
    usd: float

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usd": round(self.usd, 6),
        }


def estimate_cost(model: str, input_tokens: int, output_tokens: int = 0) -> Cost:
    """Compute USD cost. Returns zero for unknown models rather than raising."""
    rates = PRICING.get(model, {})
    usd = (
        input_tokens * rates.get("input", 0.0) / 1_000_000
        + output_tokens * rates.get("output", 0.0) / 1_000_000
    )
    return Cost(model=model, input_tokens=input_tokens, output_tokens=output_tokens, usd=usd)


def sum_costs(costs: list[Cost]) -> dict[str, float | int]:
    """Aggregate a list of costs for a single query."""
    return {
        "input_tokens": sum(c.input_tokens for c in costs),
        "output_tokens": sum(c.output_tokens for c in costs),
        "usd": round(sum(c.usd for c in costs), 6),
    }
