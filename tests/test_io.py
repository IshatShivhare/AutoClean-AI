import json

import pandas as pd
import pytest

from autoclean.io import (
    DataLoadError,
    UnsupportedFormatError,
    detect_format,
    load_frame,
    read_table,
    save_frame,
    sniff_delimiter,
)


def test_reads_sample_csv(messy_df):
    assert messy_df.shape == (16, 9)
    assert messy_df.loc[2, "Monthly_Spend"] == "$210,000"


def test_semicolon_csv_and_quotes(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text('name;amount\n"Smith; John";"1,5"\nAnn;2\n', encoding="utf-8")
    df = read_table(path)
    assert list(df.columns) == ["name", "amount"]
    assert df.loc[0, "name"] == "Smith; John"


def test_tsv(tmp_path):
    path = tmp_path / "data.tsv"
    path.write_text("a\tb\n1\tx\n2\ty\n", encoding="utf-8")
    assert read_table(path).shape == (2, 2)


def test_latin1_and_bom(tmp_path):
    latin = tmp_path / "latin.csv"
    latin.write_bytes("city,temp\nMünchen,5\nSão Paulo,30\n".encode("cp1252"))
    assert read_table(latin).loc[0, "city"] == "München"
    bom = tmp_path / "bom.csv"
    bom.write_bytes("\ufeffid,v\n1,2\n".encode())
    assert list(read_table(bom).columns) == ["id", "v"]


def test_sniff_delimiter_ignores_quoted_commas():
    assert sniff_delimiter('"a,b,c";d;e\n1;2;3') == ";"
    assert sniff_delimiter("single\n1") == ","


def test_excel_roundtrip(tmp_path):
    path = tmp_path / "book.xlsx"
    pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}).to_excel(path, index=False)
    df = read_table(path)
    assert df["x"].tolist() == [1, 2]


def test_jsonl_with_nested_values(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"id": 1, "user": {"name": "a"}, "tags": ["x", "y"]}, {"id": 2, "user": {"name": "b"}}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    df = read_table(path)
    assert set(df.columns) == {"id", "user.name", "tags"}
    assert df.loc[0, "tags"] == '["x", "y"]'


def test_json_requires_record_path(tmp_path):
    path = tmp_path / "doc.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(DataLoadError):
        read_table(path)


def test_unsupported_and_empty(tmp_path):
    with pytest.raises(UnsupportedFormatError):
        detect_format("file.pdf")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataLoadError):
        read_table(empty)


def test_parquet_keeps_types_and_fixes_mixed_columns(tmp_path):
    df = pd.DataFrame(
        {
            "when": pd.to_datetime(["2024-01-01", None]),
            "mixed": [1, "two"],
            "n": pd.array([1, None], dtype="Int64"),
        }
    )
    path = tmp_path / "x.parquet"
    save_frame(df, path)
    back = load_frame(path)
    assert pd.api.types.is_datetime64_any_dtype(back["when"])
    assert back["mixed"].tolist() == ["1", "two"]
    assert str(back["n"].dtype) == "Int64"


def test_duplicate_and_blank_column_names_are_made_unique(tmp_path):
    path = tmp_path / "cols.csv"
    path.write_text("a, ,a\n1,2,3\n", encoding="utf-8")
    df = read_table(path)
    assert len(set(df.columns)) == 3
