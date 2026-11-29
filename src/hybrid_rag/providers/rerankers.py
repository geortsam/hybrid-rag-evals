"""Cross-encoder rerankers: in-process (sentence-transformers) or a remote /rerank endpoint.

Every implementation returns scores in [0, 1] so a single abstention threshold works
regardless of backend. Raw cross-encoder logits are squashed with a sigmoid.
"""

import asyncio
import inspect
import math
from collections.abc import Sequence
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from hybrid_rag.config import RerankerSettings
from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.providers.base import ProviderError, Reranked


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


class CrossEncoderReranker:
    """Local cross-encoder. Inference runs in a worker thread to keep the event loop free."""

    def __init__(self, settings: RerankerSettings) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "HRAG_RERANKER__KIND=cross_encoder_local needs "
                "`pip install hybrid-rag[rerank-local]`"
            ) from exc
        self._s = settings
        self._model: Any = CrossEncoder(settings.model, device=settings.device)
        self._lock = asyncio.Lock()  # torch modules are not safe for concurrent forward passes

    @property
    def name(self) -> str:
        return self._s.model

    def _predict_logits(self, pairs: list[tuple[str, str]]) -> list[float]:
        import torch

        # Force raw logits; the kwarg was renamed across sentence-transformers releases.
        params = inspect.signature(self._model.predict).parameters
        kwarg = "activation_fn" if "activation_fn" in params else "activation_fct"
        out = self._model.predict(
            pairs,
            batch_size=self._s.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            **{kwarg: torch.nn.Identity()},
        )
        return [float(x) for x in out]

    async def score(self, query: str, passages: Sequence[str]) -> Reranked:
        usage = TokenUsage(model=self.name)  # in-process: nothing billed per call
        if not passages:
            return Reranked(scores=[], usage=usage)
        pairs = [(query, p) for p in passages]
        try:
            async with self._lock:
                logits = await asyncio.to_thread(self._predict_logits, pairs)
        except Exception as exc:
            raise ProviderError(self.name, f"cross-encoder inference failed: {exc}") from exc
        return Reranked(scores=[sigmoid(x) for x in logits], usage=usage)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and (
        exc.response.status_code == 429 or exc.response.status_code >= 500
    )


class HttpReranker:
    """Remote reranker.

    - ``tei``: Hugging Face text-embeddings-inference ``POST /rerank``
      ``{"query", "texts", "raw_scores": false}`` -> ``[{"index", "score"}]`` (sigmoid applied).
    - ``cohere``: ``POST /v1/rerank`` ``{"model", "query", "documents"}`` ->
      ``{"results": [{"index", "relevance_score"}]}`` (vLLM, Jina, Cohere, OpenRouter).

    Billed usage is read when the server reports it: OpenRouter's
    ``usage: {"search_units", "cost"}`` or Cohere's ``meta.billed_units.search_units``.
    """

    def __init__(self, settings: RerankerSettings, client: httpx.AsyncClient | None = None) -> None:
        if not settings.base_url:
            raise ValueError("HRAG_RERANKER__BASE_URL is required for kind=http")
        self._s = settings
        headers = {}
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key.get_secret_value()}"
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.base_url, timeout=settings.timeout_s, headers=headers
        )

    @property
    def name(self) -> str:
        return f"http:{self._s.api_style}:{self._s.model}"

    async def aclose(self) -> None:
        """Close the HTTP client, but only one this adapter created itself."""
        if self._owns_client:
            await self._client.aclose()

    async def score(self, query: str, passages: Sequence[str]) -> Reranked:
        scores: list[float] = []
        units = 0
        costs: list[float | None] = []
        for start in range(0, len(passages), self._s.batch_size):
            batch = list(passages[start : start + self._s.batch_size])
            batch_scores, batch_units, batch_cost = await self._score_batch(query, batch)
            scores.extend(batch_scores)
            units += batch_units
            costs.append(batch_cost)
        reported = None if not costs or None in costs else sum(c for c in costs if c is not None)
        usage = TokenUsage(model=self._s.model, search_units=units, reported_cost_usd=reported)
        return Reranked(scores=scores, usage=usage)

    async def _score_batch(
        self, query: str, batch: list[str]
    ) -> tuple[list[float], int, float | None]:
        if self._s.api_style == "tei":
            path = "/rerank"
            body: dict[str, Any] = {"query": query, "texts": batch, "raw_scores": False}
        else:
            path = "/v1/rerank"
            body = {"model": self._s.model, "query": query, "documents": batch}
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._s.max_retries + 1),
                wait=wait_random_exponential(multiplier=0.2, max=2.0),
                retry=retry_if_exception(_retryable),
                reraise=True,
            ):
                with attempt:
                    resp = await self._client.post(path, json=body)
                    resp.raise_for_status()
            payload = resp.json()
            items = payload if self._s.api_style == "tei" else payload["results"]
            key = "score" if self._s.api_style == "tei" else "relevance_score"
            by_index = {int(it["index"]): float(it[key]) for it in items}
            units, cost = _billed(payload) if self._s.api_style == "cohere" else (0, None)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise ProviderError(self.name, f"rerank request failed: {exc}") from exc
        if set(by_index) != set(range(len(batch))):
            raise ProviderError(self.name, "rerank response does not cover every passage")
        return [_clamp01(by_index[i]) for i in range(len(batch))], units, cost


def _billed(payload: dict[str, Any]) -> tuple[int, float | None]:
    """(search units, reported cost) from an OpenRouter- or Cohere-shaped rerank response."""
    usage = payload.get("usage")
    if isinstance(usage, dict) and "search_units" in usage:
        cost = usage.get("cost")
        return int(usage["search_units"]), float(cost) if isinstance(cost, int | float) else None
    billed = (payload.get("meta") or {}).get("billed_units") or {}
    return int(billed.get("search_units", 0)), None
