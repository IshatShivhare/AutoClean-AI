import pytest

from autoclean.llm.client import LLMError
from autoclean.llm.ml_advisor import AIFeatureChange, AIMLAdvice, advise_ml_plan, build_ml_prompt
from autoclean.ml.planner import build_ml_plan
from autoclean.profiling import profile_frame


@pytest.fixture
def plan(churn_df):
    return build_ml_plan(churn_df, profile_frame(churn_df), "churn")


def test_no_llm_keeps_plan(plan):
    result = advise_ml_plan(plan, 400, None)
    assert result.plan is plan and not result.used_ai


def test_error_keeps_plan_with_note(plan, fake_llm_factory):
    result = advise_ml_plan(plan, 400, fake_llm_factory({AIMLAdvice: LLMError("down")}))
    assert result.plan is plan and "down" in result.notes[0]


def test_valid_changes_are_applied_and_invalid_ones_dropped(plan, fake_llm_factory):
    advice = AIMLAdvice(
        summary="Contract type drives churn.",
        changes=[
            AIFeatureChange(name="monthly_charges", scaler="robust", reason="Has a long tail."),
            AIFeatureChange(name="region", include=False, reason="Weak signal."),
            AIFeatureChange(name="customer_id", include=True, reason="x"),  # identifier
            AIFeatureChange(name="tenure", encoder="onehot", reason="x"),  # numeric
            AIFeatureChange(name="ghost", include=True, reason="x"),  # unknown
            AIFeatureChange(name="contract", imputer="mean", reason="x"),  # categorical
        ],
        models=["hist_gb", "ridge", "logistic"],  # ridge is regression-only
        notes=["Check for leakage."],
    )
    result = advise_ml_plan(plan, 400, fake_llm_factory({AIMLAdvice: advice}))
    new = result.plan
    assert result.used_ai and result.discarded == 4
    assert new.feature("monthly_charges").scaler == "robust"
    assert new.feature("monthly_charges").reason.startswith("AI: ")
    assert not new.feature("region").include
    assert not new.feature("customer_id").include
    assert new.models == ["dummy", "hist_gb", "logistic"]
    assert new.summary == "Contract type drives churn." and "Check for leakage." in new.notes
    assert new.source == "ai"
    assert plan.feature("region").include  # original untouched


def test_prompt_has_no_cell_values(plan, churn_df):
    prompt = build_ml_prompt(plan, len(churn_df))
    assert "City1" not in prompt and "Month-to-month" not in prompt
    assert "contract" in prompt and "allowed_models" in prompt


def test_class_labels_reach_gemini_only_with_consent(churn_df, fake_llm_factory):
    """Regression: the imbalance note named the rare class and was always sent."""
    df = churn_df.copy()
    df.loc[df.index[:20], "churn"] = "RareDiseaseXYZ"
    plan = build_ml_plan(df, profile_frame(df), "churn")
    assert any("RareDiseaseXYZ" in note for note in plan.notes)  # shown to the user
    assert plan.minority_share == pytest.approx(0.05)
    private = build_ml_prompt(plan, len(df))
    assert "RareDiseaseXYZ" not in private and "minority_class_share" in private
    assert "RareDiseaseXYZ" in build_ml_prompt(plan, len(df), share_samples=True)
    llm = fake_llm_factory({AIMLAdvice: AIMLAdvice(summary="ok")})
    advise_ml_plan(plan, len(df), llm)
    assert "RareDiseaseXYZ" not in llm.prompts[0]
