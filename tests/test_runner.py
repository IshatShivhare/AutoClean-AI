import json
import zipfile

import joblib
import pandas as pd

from autoclean.cli import main
from autoclean.runner import run_pipeline


def test_run_pipeline_writes_complete_bundle(tmp_path, churn_df):
    source = tmp_path / "churn.csv"
    churn_df.to_csv(source, index=False)
    out = tmp_path / "bundle.zip"
    summary = run_pipeline(source, out, target="churn", echo=lambda _m: None)
    assert summary.best_model and summary.score is not None
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        assert {
            "README.txt",
            "report.html",
            "data/raw_data.csv",
            "data/cleaned_data.csv",
            "cleaning/cleaning_plan.json",
            "cleaning/clean_data.py",
            "model/model.joblib",
            "model/train.csv",
            "model/test.csv",
            "model/metrics.json",
            "model/predict.py",
        } <= names
        metrics = json.loads(archive.read("model/metrics.json"))
        assert metrics["target"] == "churn"
        archive.extract("model/model.joblib", tmp_path)
        train = pd.read_csv(archive.open("model/train.csv"))
        assert "churn" in train.columns and not train.isna().any().any()
    model = joblib.load(tmp_path / "model" / "model.joblib")
    assert len(model.predict(churn_df.drop(columns=["churn"]).head(5))) == 5


def test_cli_run_clean_only_on_json(tmp_path, capsys):
    source = tmp_path / "orders.json"
    source.write_text(
        json.dumps(
            {
                "meta": {},
                "orders": [{"id": i, "amount": f"${i},000", "who": " A "} for i in range(12)],
            }
        )
    )
    out = tmp_path / "out.zip"
    assert main(["run", str(source), "-o", str(out), "--no-ai"]) == 0
    printed = capsys.readouterr().out
    assert "Using records at orders" in printed
    with zipfile.ZipFile(out) as archive:
        cleaned = pd.read_csv(archive.open("data/cleaned_data.csv"))
        assert cleaned["amount"].iloc[3] == 3000
        assert "model/model.joblib" not in archive.namelist()


def test_cli_profile_writes_report(tmp_path, messy_csv):
    out = tmp_path / "r.html"
    assert main(["profile", str(messy_csv), "-o", str(out)]) == 0
    assert "<svg" in out.read_text(encoding="utf-8")


def test_cli_run_unknown_target(tmp_path, messy_csv, capsys):
    code = main(
        ["run", str(messy_csv), "-o", str(tmp_path / "x.zip"), "--target", "Nope", "--no-ai"]
    )
    assert code == 1
    assert "Suggested targets" in capsys.readouterr().err
