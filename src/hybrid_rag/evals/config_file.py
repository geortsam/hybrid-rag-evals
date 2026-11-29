"""Eval config files: one YAML with ``settings`` overrides, ``eval`` options and ``gate``.

``settings`` is deep-merged over the environment (``HRAG_*``), so a config can pin the
providers it was designed for (e.g. offline fakes for CI) while secrets stay in the env.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from hybrid_rag.config import Settings
from hybrid_rag.evals.schemas import EvalConfig, EvalGate


class EvalConfigFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    settings: dict[str, Any] = Field(default_factory=dict)
    eval: EvalConfig = EvalConfig()
    gate: EvalGate = EvalGate()


@dataclass(frozen=True, slots=True)
class ResolvedEvalConfig:
    settings: Settings
    eval: EvalConfig
    gate: EvalGate


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """``["generation.include_community_sources=true"]`` -> nested dict; values are YAML."""
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"expected key=value, got {pair!r}")
        *parents, leaf = key.strip().split(".")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"{key!r} conflicts with another override")
        node[leaf] = yaml.safe_load(value)
    return out


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in extra.items():
        merged[k] = (
            _merge(merged[k], v) if isinstance(v, dict) and isinstance(merged.get(k), dict) else v
        )
    return merged


def load_eval_config(
    path: Path | None, settings_overrides: dict[str, Any] | None = None, **eval_overrides: Any
) -> ResolvedEvalConfig:
    """``settings_overrides`` win over the file (and the file over the environment), so an
    experiment can change one setting without a copy of the config."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    cfg = EvalConfigFile.model_validate(raw or {})
    settings = Settings(**_merge(cfg.settings, settings_overrides or {}))
    overrides = {k: v for k, v in eval_overrides.items() if v is not None}
    return ResolvedEvalConfig(
        settings=settings,
        eval=cfg.eval.model_copy(update=overrides) if overrides else cfg.eval,
        gate=cfg.gate,
    )
