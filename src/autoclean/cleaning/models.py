"""Data models shared by the suggestion engine, the executor and the web API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from autoclean.cleaning.operations import Category


class PlanStep(BaseModel):
    operation: str
    column: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class CleaningPlan(BaseModel):
    version: int = 1
    steps: list[PlanStep] = Field(default_factory=list)


class Suggestion(BaseModel):
    """One proposed fix, shown to the user for review."""

    id: str
    column: str | None = None
    category: Category
    issue: str
    operation: str
    alternatives: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    alt_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    reasoning: str = ""
    source: Literal["rules", "ai"] = "rules"
    severity: Literal["high", "medium", "low"] = "medium"
    affected: int | None = None

    def to_step(self) -> PlanStep:
        return PlanStep(operation=self.operation, column=self.column, params=dict(self.params))


class ChangeExample(BaseModel):
    row: int
    before: str | None = None
    after: str | None = None
    kind: Literal["changed", "filled", "missing", "removed"] = "changed"


class StepResult(BaseModel):
    index: int
    operation: str
    label: str
    column: str | None = None
    status: Literal["applied", "unchanged", "skipped", "error"]
    message: str
    rows_before: int = 0
    rows_after: int = 0
    cells_changed: int = 0
    filled: int = 0
    new_missing: int = 0
    dtype_before: str | None = None
    dtype_after: str | None = None
    examples: list[ChangeExample] = Field(default_factory=list)

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after


class CleaningResult(BaseModel):
    steps: list[StepResult]
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    missing_before: int
    missing_after: int

    @property
    def applied(self) -> int:
        return sum(1 for s in self.steps if s.status == "applied")

    @property
    def failed(self) -> int:
        return sum(1 for s in self.steps if s.status in ("error", "skipped"))
