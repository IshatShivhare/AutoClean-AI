"""Ask Gemini to review a rule-based ML plan. Every change is checked before it is applied."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from autoclean.llm.client import LLMClient, LLMError
from autoclean.ml.models import USABLE_KINDS, Encoder, Imputer, MLPlan, Scaler
from autoclean.ml.training import MODEL_REGISTRY

logger = logging.getLogger(__name__)

ModelKey = Literal[tuple(MODEL_REGISTRY)]  # type: ignore[valid-type]

SYSTEM_PROMPT = """You are a senior ML engineer reviewing a preprocessing plan for tabular data.
Only change what clearly improves it: wrong encoder for the cardinality, a scaler that ignores
outliers, a feature that leaks the target (e.g. derived from the outcome) or a useless feature.
Never include identifiers. Use feature names exactly as given. Explain each change in one plain
sentence. Recommend models only from the allowed list."""


class AIFeatureChange(BaseModel):
    name: str
    include: bool | None = None
    imputer: Imputer | None = None
    encoder: Encoder | None = None
    scaler: Scaler | None = None
    reason: str


class AIMLAdvice(BaseModel):
    summary: str = Field(description="Two sentences: what matters most in this plan")
    changes: list[AIFeatureChange] = Field(default_factory=list)
    models: list[ModelKey] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list, description="At most 3 short cautions")


@dataclass
class MLAdviceResult:
    plan: MLPlan
    used_ai: bool
    discarded: int = 0
    notes: list[str] = field(default_factory=list)


def build_ml_prompt(plan: MLPlan, rows: int, *, share_samples: bool = False) -> str:
    """Column names and statistics only; notes (which can quote class labels) need consent."""
    context = {
        "target": plan.target,
        "task": plan.task,
        "rows": rows,
        "minority_class_share": plan.minority_share,
        "features": [
            f.model_dump(include={"name", "kind", "include", "reason", "imputer", "encoder",
                                  "scaler", "cardinality", "missing_pct", "importance"})
            for f in plan.features
        ],
        "allowed_models": [k for k, s in MODEL_REGISTRY.items() if plan.task in s.tasks],
    }  # fmt: skip
    if share_samples:
        context["rule_notes"] = plan.notes
    return "ML preparation plan:\n" + json.dumps(context, indent=1, default=str)


def apply_ml_advice(plan: MLPlan, advice: AIMLAdvice) -> tuple[MLPlan, int]:
    updated = plan.model_copy(deep=True)
    discarded = 0
    for change in advice.changes:
        spec = updated.feature(change.name)
        if spec is None or spec.name == plan.target:
            discarded += 1
            continue
        if change.include and spec.kind not in USABLE_KINDS:
            discarded += 1
            continue
        if (
            change.encoder
            and change.encoder != "none"
            and spec.kind not in ("categorical", "boolean")
        ):
            discarded += 1
            continue
        if change.scaler and change.scaler != "none" and spec.kind not in ("numeric", "datetime"):
            discarded += 1
            continue
        if change.imputer in ("mean", "median") and spec.kind in ("categorical", "boolean"):
            discarded += 1
            continue
        if change.include is not None:
            spec.include = change.include
        for attr in ("imputer", "encoder", "scaler"):
            value = getattr(change, attr)
            if value is not None:
                setattr(spec, attr, value)
        if change.reason.strip():
            spec.reason = "AI: " + change.reason.strip()[:300]
    models = [m for m in advice.models if plan.task in MODEL_REGISTRY[m].tasks]
    if models:
        updated.models = ["dummy", *[m for m in dict.fromkeys(models) if m != "dummy"]]
    updated.notes = [*plan.notes, *[n.strip()[:300] for n in advice.notes[:3] if n.strip()]]
    updated.summary = advice.summary.strip() or None
    updated.source = "ai"
    return updated, discarded


def advise_ml_plan(
    plan: MLPlan, rows: int, llm: LLMClient | None, *, share_samples: bool = False
) -> MLAdviceResult:
    if llm is None:
        return MLAdviceResult(plan=plan, used_ai=False)
    try:
        advice = llm.generate(
            build_ml_prompt(plan, rows, share_samples=share_samples),
            AIMLAdvice,
            system=SYSTEM_PROMPT,
        )
    except LLMError as exc:
        return MLAdviceResult(
            plan=plan,
            used_ai=False,
            notes=[f"AI review unavailable: {exc} Using the rule-based plan."],
        )
    updated, discarded = apply_ml_advice(plan, advice)
    notes = (
        [f"{discarded} AI change(s) were ignored because they did not fit the data."]
        if discarded
        else []
    )
    if not any(f.include for f in updated.features):
        return MLAdviceResult(
            plan=plan, used_ai=False, notes=["AI review removed every feature; it was ignored."]
        )
    return MLAdviceResult(plan=updated, used_ai=True, discarded=discarded, notes=notes)
