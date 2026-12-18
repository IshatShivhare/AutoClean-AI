"""
Data Profiler for AI-Driven Data Cleaning Tool

This module provides a comprehensive data quality analysis for tabular data files.
It identifies common data integrity issues and generates a structured JSON profile
designed to be consumed by a Large Language Model for generating cleaning
recommendations.
"""

import json
import random
import sys
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
from ydata_profiling import ProfileReport

# --- Constants ---
# Percentage of missing values to be considered "high".
HIGH_MISSING_THRESHOLD = 0.20


def _detect_file_type(file_path: str) -> str:
    """
    Detects the file type from the file extension.

    This is a helper function to determine how to read the file based on its extension.

    Args:
        file_path (str): Path to the file.
        
    Returns:
        str: The detected file type ('csv', 'tsv', 'txt', or 'excel').
        
    Raises:
        ValueError: If the file extension is not supported.
    """
    extension = file_path.lower().split('.')[-1]
    if extension == 'csv':
        return 'csv'
    elif extension in ['tsv', 'txt']:
        return 'tsv'
    elif extension in ['xls', 'xlsx']:
        return 'excel'
    else:
        raise ValueError(
            f"Unsupported file format: .{extension}. "
            f"Supported formats: CSV, TSV, TXT, XLS, XLSX"
        )


def _read_file(file_path: str) -> pd.DataFrame:
    """
    Reads various tabular file formats into a pandas DataFrame.

    This function uses the detected file type to call the appropriate pandas read function.

    Args:
        file_path (str): Path to the file to read.
        
    Returns:
        pd.DataFrame: The loaded dataframe.
        
    Raises:
        ValueError: If the file format is not supported.
        FileNotFoundError: If the file does not exist.
        Exception: For other pandas reading errors.
    """
    file_type = _detect_file_type(file_path)
    
    if file_type == 'csv':
        return pd.read_csv(file_path)
    elif file_type == 'tsv':
        return pd.read_csv(file_path, sep='\t')
    elif file_type == 'excel':
        return pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")


def extract_critical_profile(profile: dict) -> dict:
    critical = { "file_summary": profile["file_summary"], "column_analysis": {} }
    for col, data in profile["column_analysis"].items():
        critical["column_analysis"][col] = {
            "data_type":        data["data_type"],
            "missing_values":   data["missing_values"],
            "unique_values":    data["unique_values"],
            "stats":            data["stats"],
            "potential_issues": data["potential_issues"]
        }
    return critical

def profile_data(file_path: str) -> dict:
    """
    Analyzes a tabular data file for data quality issues and returns a structured profile.
    """
    try:
        df = _read_file(file_path)
    except Exception as e:
        raise Exception(f"Failed to read or parse file: {e}")

    report = ProfileReport(df, minimal=True)
    report.to_file("eda_report.html")
    
    desc = report.description_set
    
    profile = {
        "file_summary": {
            "total_rows": int(desc.table.get("n", len(df))),
            "total_columns": int(desc.table.get("n_var", len(df.columns))),
            "duplicate_rows": int(desc.table.get("n_duplicates", df.duplicated().sum()))
        },
        "column_analysis": {}
    }
    
    variables = desc.variables
    for col, col_desc in variables.items():
        data_type = str(col_desc.get("type", "Unknown"))
        missing_count = col_desc.get("n_missing", 0)
        p_missing = col_desc.get("p_missing", 0.0)
        unique_count = col_desc.get("n_unique", 0)
        
        stats = {}
        if data_type == "Numeric":
            stats["mean"] = col_desc.get("mean")
            stats["median"] = col_desc.get("50%")
            stats["std_dev"] = col_desc.get("std")
            stats["min"] = col_desc.get("min")
            stats["max"] = col_desc.get("max")
        elif data_type in ["Categorical", "Text", "Boolean"]:
            stats["mode"] = col_desc.get("top")
            stats["mode_frequency"] = col_desc.get("freq")
            
        stats = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) 
                 for k, v in stats.items() if v is not None}
        
        issues = []
        if p_missing > 0.20:
            issues.append("High missing value percentage")
        
        if col_desc.get("n_extreme_obs", 0) > 0:
            issues.append("Potential outliers detected")
            
        if _has_inconsistent_casing(df[col]):
            issues.append("Inconsistent text casing")
            
        unique_values_dict = { "count": int(unique_count) }
        
        # Include sample values for non-numerical/ID columns with manageable unique values
        if data_type in ["Categorical", "Text", "Boolean"] and 0 < unique_count <= 100:
            sample_vals = df[col].dropna().unique().tolist()
            unique_values_dict["sample_values"] = [
                v if isinstance(v, (int, float, str, bool)) else str(v) 
                for v in sample_vals[:100]
            ]
            
        profile["column_analysis"][col] = {
            "data_type": data_type,
            "missing_values": { "count": int(missing_count), "percentage": round(p_missing * 100, 2) },
            "unique_values": unique_values_dict,
            "stats": stats,
            "potential_issues": issues
        }

    return extract_critical_profile(profile)


def _has_inconsistent_casing(col_data: pd.Series) -> bool:
    """
    Detects if a string column has values that only differ by their case.

    This is done by comparing the number of unique values before and after
    converting the column to lowercase.

    Args:
        col_data: The pandas Series representing the column.

    Returns:
        True if inconsistent casing is detected, False otherwise.
    """
    clean_data = col_data.dropna().astype(str)
    if clean_data.empty:
        return False
    
    unique_original = set(clean_data.unique())
    unique_lowercased = set(clean_data.str.lower().unique())
    
    return len(unique_lowercased) < len(unique_original)


def save_profile_to_json(profile: dict, output_path: str) -> None:
    """
    Saves the generated data profile dictionary to a JSON file.

    Args:
        profile: The data profile dictionary.
        output_path: The path to save the JSON file to.
    """
    with open(output_path, 'w') as f:
        json.dump(profile, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_profiler.py <path_to_file> [output_json_path]")
        print("Supported formats: CSV, TSV, TXT, XLS, XLSX")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "data_profile.json"

    try:
        print(f"Profiling data from: {input_file}")
        data_profile = profile_data(input_file)
        save_profile_to_json(data_profile, output_file)
        print(f"Profile successfully saved to: {output_file}")
        print("\n--- File Summary ---")
        summary = data_profile['file_summary']
        print(f"  Total Rows: {summary['total_rows']}")
        print(f"  Total Columns: {summary['total_columns']}")
        print(f"  Duplicate Rows: {summary['duplicate_rows']}")
        print("--------------------")
    except Exception as e:
        print(f"\nAn error occurred: {e}", file=sys.stderr)
        sys.exit(1)
