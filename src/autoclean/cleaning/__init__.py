"""Cleaning: operations, rule-based suggestions, plan execution and script export."""

from autoclean.cleaning.executor import apply_plan
from autoclean.cleaning.models import CleaningPlan, CleaningResult, PlanStep, StepResult, Suggestion
from autoclean.cleaning.operations import OPERATIONS, get_operation

__all__ = [
    "OPERATIONS",
    "CleaningPlan",
    "CleaningResult",
    "PlanStep",
    "StepResult",
    "Suggestion",
    "apply_plan",
    "get_operation",
]
