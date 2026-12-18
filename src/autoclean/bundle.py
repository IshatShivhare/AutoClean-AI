"""Assemble the downloadable bundle: data, plans, scripts, report and model."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel
from sklearn.pipeline import Pipeline

from autoclean import __version__
from autoclean.cleaning.codegen import plan_to_script
from autoclean.cleaning.models import CleaningPlan, CleaningResult
from autoclean.ml.models import MLPlan, TrainingResult
from autoclean.ml.pipeline import PreparedData

Files = dict[str, bytes]

PREDICT_SCRIPT = '''"""Score new rows with the model trained in AutoClean AI.

Usage:
    python ../cleaning/clean_data.py new_rows.csv new_rows_clean.csv
    python predict.py new_rows_clean.csv predictions.csv

Loading model.joblib requires the same libraries it was trained with:
    pip install autoclean-ai   (or: scikit-learn pandas joblib + the autoclean package)
"""

import sys

import joblib
import pandas as pd

model = joblib.load("model.joblib")
rows = pd.read_csv(sys.argv[1])
rows["prediction"] = model.predict(rows)
target = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
rows.to_csv(target, index=False)
print(f"Wrote {len(rows):,} predictions to {target}")
'''


def _json(model: BaseModel | dict | list) -> bytes:
    if isinstance(model, BaseModel):
        return model.model_dump_json(indent=2).encode()
    return json.dumps(model, indent=2, default=str).encode()


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def cleaning_files(
    plan: CleaningPlan, result: CleaningResult, raw: pd.DataFrame, cleaned: pd.DataFrame
) -> Files:
    return {
        "data/raw_data.csv": _csv(raw),
        "data/cleaned_data.csv": _csv(cleaned),
        "cleaning/cleaning_plan.json": _json(plan),
        "cleaning/cleaning_log.json": _json(result),
        "cleaning/clean_data.py": plan_to_script(
            plan, input_name="../data/raw_data.csv", output_name="cleaned_data.csv"
        ).encode(),
    }


def transformed_split(model: Pipeline, prepared: PreparedData, target: str) -> Files:
    prep = model.named_steps["prep"]
    train = prep.transform(prepared.X_train).assign(**{target: prepared.y_train.to_numpy()})
    test = prep.transform(prepared.X_test).assign(**{target: prepared.y_test.to_numpy()})
    return {"model/train.csv": _csv(train), "model/test.csv": _csv(test)}


def model_files(
    plan: MLPlan, training: TrainingResult, model: Pipeline, prepared: PreparedData | None = None
) -> Files:
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    prep_buffer = io.BytesIO()
    joblib.dump(model.named_steps["prep"], prep_buffer)
    files = {
        "model/ml_plan.json": _json(plan),
        "model/metrics.json": _json(training),
        "model/model.joblib": buffer.getvalue(),
        "model/preprocessor.joblib": prep_buffer.getvalue(),
        "model/predict.py": PREDICT_SCRIPT.encode(),
    }
    if prepared is not None:
        files.update(transformed_split(model, prepared, plan.target))
    return files


def readme(name: str, files: Files) -> bytes:
    lines = [
        f"AutoClean AI bundle for {name}",
        f"Created with AutoClean AI {__version__}.",
        "",
        "Contents",
        "--------",
    ]
    descriptions = {
        "report.html": "Data quality report: profile before and after cleaning, every change, model results.",
        "data/raw_data.csv": "The table as it was loaded.",
        "data/cleaned_data.csv": "The table after the approved cleaning steps.",
        "cleaning/cleaning_plan.json": "The approved steps (can be re-applied with `autoclean clean`).",
        "cleaning/cleaning_log.json": "What each step changed, with examples.",
        "cleaning/clean_data.py": "Standalone script that repeats the cleaning (pandas + numpy only).",
        "model/ml_plan.json": "How each column was prepared for modelling.",
        "model/metrics.json": "Cross-validation and test scores for every model.",
        "model/model.joblib": "Best model with its preprocessing, fitted on the training split.",
        "model/preprocessor.joblib": "Just the preprocessing step, fitted on the training split.",
        "model/train.csv": "Training rows after preprocessing (model-ready features + target).",
        "model/test.csv": "Held-out test rows after preprocessing.",
        "model/predict.py": "Example: score new rows with model.joblib.",
    }
    for path in sorted(files):
        lines.append(f"{path:<30} {descriptions.get(path, '')}".rstrip())
    return ("\n".join(lines) + "\n").encode()


def write_zip(path: str | Path, name: str, files: Files) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", readme(name, files))
        for member, data in sorted(files.items()):
            archive.writestr(member, data)
    return path
