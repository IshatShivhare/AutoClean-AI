import joblib
import numpy as np
import pandas as pd
import pytest

from autoclean.cleaning import CleaningPlan, apply_plan
from autoclean.cleaning.rules import detect_issues
from autoclean.ml.analysis import infer_task, suggest_targets
from autoclean.ml.models import MLDataError
from autoclean.ml.pipeline import build_preprocessor, split_data
from autoclean.ml.planner import build_ml_plan, validate_plan
from autoclean.ml.training import train_models
from autoclean.profiling import profile_frame


@pytest.fixture
def churn_plan(churn_df):
    return build_ml_plan(churn_df, profile_frame(churn_df), "churn")


def test_suggest_targets_ranks_outcome_first(churn_df):
    suggestions = suggest_targets(churn_df, profile_frame(churn_df))
    assert suggestions[0].column == "churn"
    assert suggestions[0].task == "classification" and suggestions[0].classes == 2
    assert "customer_id" not in [s.column for s in suggestions]


def test_infer_task():
    assert infer_task(pd.Series([1.5, 2.25, 3.1])) == "regression"
    assert infer_task(pd.Series([0, 1, 1, 0])) == "classification"
    assert infer_task(pd.Series(["a", "b"])) == "classification"
    assert infer_task(pd.Series(range(100))) == "regression"


def test_plan_rules(churn_plan):
    plan = churn_plan
    f = plan.feature
    assert plan.task == "classification" and plan.stratify
    assert not f("customer_id").include and "identifier" in f("customer_id").reason
    assert f("signup_date").kind == "datetime" and "dayofweek" in f("signup_date").date_parts
    assert f("city").encoder == "target"
    assert f("contract").encoder == "onehot"
    assert f("tenure").imputer in ("mean", "median")
    assert f("region").imputer == "most_frequent"
    assert f("contract").importance is not None
    assert plan.models == ["dummy", "logistic", "random_forest", "hist_gb"]


def test_preprocessor_is_fitted_on_training_rows_only(churn_df, churn_plan):
    plan = churn_plan.model_copy(deep=True)
    plan.feature("monthly_charges").scaler = "standard"
    data = split_data(churn_df, plan)
    prep = build_preprocessor(plan).fit(data.X_train, data.y_train)
    scaler = prep.named_transformers_["monthly_charges"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(data.X_train["monthly_charges"].mean())
    assert scaler.mean_[0] != pytest.approx(churn_df["monthly_charges"].mean(), abs=1e-9)
    out = prep.transform(data.X_test)
    assert not out.isna().any().any()
    assert "signup_date_month" in out.columns and "contract_One year" in out.columns


def test_training_end_to_end_and_reload(tmp_path, churn_df, churn_plan):
    data = split_data(churn_df, churn_plan)
    assert data.stratified
    result, model = train_models(data, churn_plan)
    assert result.best_model != "dummy"
    best = result.best()
    assert best.cv_mean is not None and "f1_macro" in best.test and "roc_auc" in best.test
    assert result.cv_folds == 5
    assert result.confusion_matrix and len(result.confusion_matrix) == 2
    assert result.importance and result.importance[0].feature in churn_df.columns
    assert result.n_features_out > result.n_features_in

    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)
    new = churn_df.head(3).copy()
    new.loc[new.index[0], "region"] = "Mars"  # unseen category
    new.loc[new.index[1], "tenure"] = np.nan
    new.loc[new.index[2], "city"] = "Nowhere"
    assert len(loaded.predict(new)) == 3


def test_regression(churn_df):
    df = churn_df.drop(columns=["churn"])
    plan = build_ml_plan(df, profile_frame(df), "monthly_charges")
    assert plan.task == "regression"
    result, _ = train_models(split_data(df, plan), plan)
    assert result.primary_metric == "r2"
    assert {"r2", "mae", "rmse"} <= set(result.best().test)
    assert result.confusion_matrix is None


def test_tiny_cleaned_sample_still_trains(messy_df):
    steps = [s.to_step() for s in detect_issues(profile_frame(messy_df))]
    cleaned, _ = apply_plan(messy_df, CleaningPlan(steps=steps))
    plan = build_ml_plan(cleaned, profile_frame(cleaned), "Status")
    result, _ = train_models(split_data(cleaned, plan), plan)
    assert result.rows_train + result.rows_test == 15
    assert any("noisy" in n for n in plan.notes)


def test_large_training_sets_cross_validate_on_a_sample(churn_df, monkeypatch):
    import autoclean.ml.training as training

    monkeypatch.setattr(training, "CV_MAX_ROWS", 100)
    plan = build_ml_plan(churn_df, profile_frame(churn_df), "churn")
    plan.models = ["dummy", "logistic"]
    result, _ = train_models(split_data(churn_df, plan), plan)
    assert any("random sample of 100" in w for w in result.warnings)
    assert result.rows_train == 320  # the final fit still uses every training row


def test_rare_classes_fall_back_to_random_split(churn_df):
    df = churn_df.copy()
    df.loc[df.index[0], "churn"] = "Maybe"  # a single-member class
    plan = build_ml_plan(df, profile_frame(df), "churn")
    data = split_data(df, plan)
    assert not data.stratified
    assert any("random split" in w for w in data.warnings)


def test_too_few_rows_and_single_class():
    df = pd.DataFrame({"x": range(8), "y": ["a", "b"] * 4})
    plan = build_ml_plan(df, profile_frame(df), "y")
    with pytest.raises(MLDataError, match="at least 10"):
        split_data(df, plan)
    df = pd.DataFrame({"x": range(20), "y": ["a"] * 20})
    plan = build_ml_plan(df.assign(y=["a", "b"] * 10), profile_frame(df), "y")
    with pytest.raises(MLDataError, match="one class"):
        split_data(df, plan)


def test_validate_plan_fixes_user_edits(churn_df, churn_plan):
    plan = churn_plan.model_copy(deep=True)
    plan.feature("contract").encoder = "none"
    plan.feature("tenure").imputer = "none"
    plan.feature("customer_id").include = True
    plan.models = ["teleport"]
    fixed, notes = validate_plan(plan, churn_df)
    assert fixed.feature("contract").encoder == "onehot"
    assert fixed.feature("tenure").imputer == "median"
    assert not fixed.feature("customer_id").include
    assert fixed.models == ["dummy", "logistic", "random_forest", "hist_gb"]
    assert len(notes) == 4
    for spec in fixed.features:
        spec.include = False
    with pytest.raises(MLDataError, match="at least one feature"):
        validate_plan(fixed, churn_df)
