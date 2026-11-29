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


def load_eval_config(path: Path | None, **eval_overrides: Any) -> ResolvedEvalConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    cfg = EvalConfigFile.model_validate(raw or {})
    settings = Settings(**cfg.settings)
    overrides = {k: v for k, v in eval_overrides.items() if v is not None}
    return ResolvedEvalConfig(
        settings=settings,
        eval=cfg.eval.model_copy(update=overrides) if overrides else cfg.eval,
        gate=cfg.gate,
    )
