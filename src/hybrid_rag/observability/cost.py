"""Token-cost estimation from a user-maintained price table (``config/pricing.yaml``).

Prices change often and differ per contract, so none are hard-coded. Models missing from
the table make the estimate ``priced=False`` instead of silently reporting $0.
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


class PriceTable(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    models: dict[str, ModelPrice] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "PriceTable":
        if not path.exists():
            return cls()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)

    def estimate(self, usages: Iterable[TokenUsage]) -> CostEstimate:
        usd = 0.0
        priced = True
        for u in usages:
            price = self.models.get(u.model)
            if price is None:
                priced = False
                continue
            usd += (
                u.prompt_tokens * price.input_per_mtok + u.completion_tokens * price.output_per_mtok
            ) / 1_000_000
        return CostEstimate(usd=round(usd, 8), priced=priced)
