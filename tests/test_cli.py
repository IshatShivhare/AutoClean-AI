import json

import pandas as pd

from autoclean.cli import main


def test_clean_command(tmp_path, messy_csv, capsys):
    plan = {
        "steps": [
            {"operation": "drop_duplicates"},
            {"operation": "to_numeric", "column": "Monthly_Spend"},
            {"operation": "fill_median", "column": "Age"},
        ]
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    out = tmp_path / "out" / "clean.csv"
    code = main(["clean", str(messy_csv), "--plan", str(plan_path), "-o", str(out)])
    assert code == 0
    df = pd.read_csv(out)
    assert len(df) == 15 and df["Age"].isna().sum() == 0
    assert "Removed 1 duplicate row" in capsys.readouterr().out


def test_clean_command_reports_failed_steps(tmp_path, messy_csv):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"steps": [{"operation": "fill_mean", "column": "x"}]}))
    assert (
        main(["clean", str(messy_csv), "--plan", str(plan_path), "-o", str(tmp_path / "o.csv")])
        == 2
    )


def test_missing_file_is_a_clean_error(tmp_path, capsys):
    code = main(["clean", str(tmp_path / "nope.csv"), "--plan", "p.json", "-o", "o.csv"])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_check_ai_without_key(monkeypatch, capsys):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("autoclean.config.load_dotenv", lambda *_, **__: None)
    assert main(["check-ai"]) == 1
    assert "No Gemini API key" in capsys.readouterr().out
