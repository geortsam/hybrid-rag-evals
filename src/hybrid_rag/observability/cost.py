"""Cost of a request: provider-reported where available, otherwise from a price table.

Some providers (OpenRouter) report the billed cost of every call; that figure wins. For the
rest, ``config/pricing.yaml`` prices tokens and rerank searches. Prices change often and
differ per contract, so none are hard-coded. A billable call whose model is missing from the
table makes the estimate ``priced=False`` instead of silently reporting $0.
"""

from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat

from hybrid_rag.domain.models import CostEstimate, TokenUsage


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_mtok: NonNegativeFloat = Field(default=0.0, description="USD per 1M input tokens.")
    output_per_mtok: NonNegativeFloat = Field(default=0.0, description="USD per 1M output tokens.")
    per_search_usd: NonNegativeFloat = Field(
        default=0.0, description="USD per billed rerank search unit."
    )


class PriceTable(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    models: dict[str, ModelPrice] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "PriceTable":
        if not path.exists():
            return cls()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)

    def cost_of(self, usage: TokenUsage) -> float | None:
        """USD for one usage record; None when it is billable but cannot be priced."""
        if usage.reported_cost_usd is not None:
            return usage.reported_cost_usd
        if not usage.billable:
            return 0.0
        price = self.models.get(usage.model)
        if price is None:
            return None
        return (
            usage.prompt_tokens * price.input_per_mtok
            + usage.completion_tokens * price.output_per_mtok
        ) / 1_000_000 + usage.search_units * price.per_search_usd

    def estimate(self, usages: Iterable[TokenUsage]) -> CostEstimate:
        usd = 0.0
        reported = 0.0
        priced = True
        for u in usages:
            cost = self.cost_of(u)
            if cost is None:
                priced = False
                continue
            usd += cost
            if u.reported_cost_usd is not None:
                reported += cost
        return CostEstimate(usd=round(usd, 8), priced=priced, reported_usd=round(reported, 8))
