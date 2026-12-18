"""
This module provides a comprehensive set of functions for cleaning pandas DataFrames.

It includes handlers for common data quality issues such as missing values,
duplicates, outliers, inconsistent data types, and formatting problems. The main
function, `apply_cleaning_plan`, orchestrates the cleaning process by executing
a series of operations defined in a cleaning plan. A `ChangeLogger` class is
used to track all modifications made to the DataFrame.
"""
import pandas as pd
import numpy as np
import inspect

# --------------------------------------------------------------------------
# Change Logger Class
# --------------------------------------------------------------------------

class ChangeLogger:
    """A class to log changes made to a DataFrame during the cleaning process."""
    def __init__(self):
        """Initializes the ChangeLogger with an empty list of logs."""
        self.logs = []

    def log_change(self, operation, column, message, before_df, after_df):
        """
        Records a single cleaning operation.

        Args:
            operation (str): The name of the cleaning operation performed.
            column (str): The name of the column that was modified.
            message (str): A descriptive message about the change.
            before_df (pd.DataFrame): A copy of the DataFrame before the change.
            after_df (pd.DataFrame): The DataFrame after the change.
        """
        change_details = {
            "operation": operation,
            "column": column,
            "message": message,
            "changes": self.get_diff(before_df, after_df)
        }
        self.logs.append(change_details)

    def get_diff(self, before_df, after_df):
        """
        A simplified diff function to check if a DataFrame was modified.

        Args:
            before_df (pd.DataFrame): The DataFrame before an operation.
            after_df (pd.DataFrame): The DataFrame after an operation.

        Returns:
            str: A message indicating whether the DataFrame was modified.
        """
        # This is a simplified diff for demonstration.
        # A more robust implementation would handle different change types.
        if not before_df.equals(after_df):
            return "DataFrame was modified."
        return "No changes detected."

# --------------------------------------------------------------------------
# Missing Value Handlers
# --------------------------------------------------------------------------

def fill_with_mean(df, column):
    """Fills missing values in a numeric column with its mean."""
    if pd.api.types.is_numeric_dtype(df[column]):
        fill_value = df[column].mean()
        df[column] = df[column].fillna(fill_value)
        return f"Filled missing values in '{column}' with mean ({fill_value:.2f})."
    return f"Column '{column}' is not numeric, cannot fill with mean."

def fill_with_median(df, column):
    """Fills missing values in a numeric column with its median."""
    if pd.api.types.is_numeric_dtype(df[column]):
        fill_value = df[column].median()
        df[column] = df[column].fillna(fill_value)
        return f"Filled missing values in '{column}' with median ({fill_value:.2f})."
    return f"Column '{column}' is not numeric, cannot fill with median."

def fill_with_mode(df, column):
    """Fills missing values in a column with its mode."""
    mode_values = df[column].mode()
    if len(mode_values) > 0:
        fill_value = mode_values[0]
        df[column] = df[column].fillna(fill_value)
        return f"Filled missing values in '{column}' with mode ('{fill_value}')."
    return f"No mode found for column '{column}'."

def fill_with_constant(df, column, constant=0):
    """Fills missing values in a column with a specified constant."""
    df[column] = df[column].fillna(constant)
    return f"Filled missing values in '{column}' with constant value ({constant})."

def drop_missing_rows(df, column):
    """Drops rows that have missing values in the specified column."""
    initial_rows = len(df)
    df.dropna(subset=[column], inplace=True)
    rows_dropped = initial_rows - len(df)
    return f"Dropped {rows_dropped} rows with missing values in '{column}'."

def fill_forward(df, column):
    """Fills missing values using the last valid observation (forward fill)."""
    df[column] = df[column].ffill()
    return f"Forward-filled missing values in '{column}'."

def fill_backward(df, column):
    """Fills missing values using the next valid observation (backward fill)."""
    df[column] = df[column].bfill()
    return f"Backward-filled missing values in '{column}'."

# --------------------------------------------------------------------------
# Duplicate Handling
# --------------------------------------------------------------------------

def drop_duplicate_rows(df):
    """Drops duplicate rows from the entire DataFrame."""
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    rows_dropped = initial_rows - len(df)
    return f"Dropped {rows_dropped} duplicate rows."

# --------------------------------------------------------------------------
# Outlier Handling
# --------------------------------------------------------------------------

def remove_outlier_rows_iqr(df, column):
    """Removes rows with outliers in a numeric column based on the IQR method."""
    if not pd.api.types.is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric, cannot remove outliers with IQR."
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    initial_rows = len(df)
    df.drop(df[(df[column] < lower_bound) | (df[column] > upper_bound)].index, inplace=True)
    df.reset_index(drop=True, inplace=True)
    rows_removed = initial_rows - len(df)
    return f"Removed {rows_removed} outlier rows from '{column}' using IQR method."

def cap_outliers_iqr(df, column):
    """Caps outliers in a numeric column at the IQR boundaries."""
    if not pd.api.types.is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric, cannot cap outliers with IQR."
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
    df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])
    return f"Capped outliers in '{column}' using IQR boundaries."

def remove_outlier_rows_zscore(df, column, threshold=3):
    """Removes rows with outliers in a numeric column based on Z-score."""
    if not pd.api.types.is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numeric, cannot remove outliers with Z-score."
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    initial_rows = len(df)
    df.drop(df[z_scores > threshold].index, inplace=True)
    df.reset_index(drop=True, inplace=True)
    rows_removed = initial_rows - len(df)
    return f"Removed {rows_removed} outlier rows from '{column}' using Z-score (threshold={threshold})."

# --------------------------------------------------------------------------
# Data Type & Format Standardization
# --------------------------------------------------------------------------

def convert_to_integer(df, column):
    """Converts a column to integer type, handling conversion errors."""
    df[column] = pd.to_numeric(df[column], errors='coerce').astype('Int64')
    return f"Converted '{column}' to integer format."

def convert_to_numeric(df, column):
    """Converts a column to a generic numeric type, handling conversion errors."""
    df[column] = pd.to_numeric(df[column], errors='coerce')
    return f"Converted '{column}' to numeric format."

def convert_to_datetime(df, column):
    """Converts a column to datetime objects, attempting to parse various formats."""
    # Try multiple date formats for better parsing
    df[column] = pd.to_datetime(df[column], errors='coerce', format='mixed')
    return f"Converted '{column}' to datetime format."

def convert_to_string(df, column):
    """Converts a column to string type."""
    df[column] = df[column].astype(str)
    return f"Converted '{column}' to string format."

def strip_currency_and_convert(df, column):
    """Strips currency symbols and commas from a string column and converts it to numeric."""
    if pd.api.types.is_string_dtype(df[column]) or df[column].dtype == 'object':
        df[column] = df[column].astype(str).replace({r'[\$,]': ''}, regex=True)
        df[column] = pd.to_numeric(df[column], errors='coerce')
        return f"Stripped currency symbols from '{column}' and converted to numeric."
    return f"Column '{column}' is not a string, cannot strip currency."

# --------------------------------------------------------------------------
# Label Normalization & Text Cleaning
# --------------------------------------------------------------------------

def map_values(df, column, mapping=None):
    """
    Maps values in a column using a provided dictionary.
    
    Args:
        df: DataFrame
        column: Column name
        mapping: Dictionary mapping old values to new values
                 e.g., {"USA": "United States", "U.S.A": "United States"}
    """
    if mapping is None:
        return f"No mapping provided for column '{column}'."
    
    if not isinstance(mapping, dict):
        return f"Invalid mapping format for column '{column}'. Must be a dictionary."
    
    # Apply mapping
    values_mapped = df[column].replace(mapping)
    changed_count = (df[column] != values_mapped).sum()
    df[column] = values_mapped
    
    return f"Mapped {changed_count} values in '{column}' using provided mapping."

def normalize_values(df, column, mapping=None):
    """
    Normalizes values in a column based on a provided mapping.
    Accepts either:
    1. A dictionary: {"old_value": "new_value"}
    2. A list of dictionaries: [{"old_value": "USA", "new_value": "United States"}]
    
    Args:
        df: DataFrame
        column: Column name
        mapping: Mapping in either format above
    """
    if mapping is None:
        return f"No mapping provided for column '{column}'."
    
    mapping_dict = {}
    # Handle list of dictionaries format
    if isinstance(mapping, list):
        if not all(isinstance(item, dict) for item in mapping):
            return f"Invalid mapping format for column '{column}'. List must contain dictionaries."
        
        # Convert list of dicts to single mapping dict
        for item in mapping:
            if 'old_value' in item and 'new_value' in item:
                mapping_dict[item['old_value']] = item['new_value']
            else:
                return f"Invalid mapping item in column '{column}'. Must have 'old_value' and 'new_value' keys."
    
    # Handle dictionary format
    elif isinstance(mapping, dict):
        mapping_dict = mapping
    else:
        return f"Invalid mapping format for column '{column}'. Must be a dictionary or list of dictionaries."
    
    # Apply normalization
    values_normalized = df[column].replace(mapping_dict)
    changed_count = (df[column] != values_normalized).sum()
    df[column] = values_normalized
    
    return f"Normalized {changed_count} values in '{column}' using the provided map."

def change_text_case(df, column, case='lower'):
    """Changes the case of text in a string column (lower, upper, or title)."""
    if pd.api.types.is_string_dtype(df[column]) or df[column].dtype == 'object':
        if case == 'lower':
            df[column] = df[column].astype(str).str.lower()
        elif case == 'upper':
            df[column] = df[column].astype(str).str.upper()
        elif case == 'title':
            df[column] = df[column].astype(str).str.title()
        return f"Converted text in '{column}' to {case} case."
    return f"Column '{column}' is not a string, cannot change case."

def strip_whitespace(df, column):
    """Strips leading and trailing whitespace from a string column."""
    if pd.api.types.is_string_dtype(df[column]) or df[column].dtype == 'object':
        df[column] = df[column].astype(str).str.strip()
        return f"Stripped leading/trailing whitespace from '{column}'."
    return f"Column '{column}' is not a string, cannot strip whitespace."

# --------------------------------------------------------------------------
# Operation Priority Order
# --------------------------------------------------------------------------

def get_operation_priority(action_type):
    """
    Define the priority order for cleaning operations.
    Lower numbers = higher priority (executed first)
    """
    priority_map = {
        # Phase 1: Remove duplicates first
        'drop_duplicate_rows': 1,
        
        # Phase 2: Text cleaning (before type conversion)
        'strip_whitespace': 2,
        'change_text_case': 3,
        
        # Phase 3: Format standardization (currency, etc.)
        'strip_currency_and_convert': 4,
        
        # Phase 4: Data type conversions
        'convert_to_string': 5,
        'convert_to_integer': 6,
        'convert_to_numeric': 7,
        'convert_to_datetime': 8,
        
        # Phase 5: Value mapping (after text cleaning)
        'map_values': 9,
        'normalize_values': 10,
        
        # Phase 6: Handle missing values (after type conversion)
        'fill_with_mean': 11,
        'fill_with_median': 12,
        'fill_with_mode': 13,
        'fill_with_constant': 14,
        'fill_forward': 15,
        'fill_backward': 16,
        'drop_missing_rows': 17,
        
        # Phase 7: Outlier handling (after missing values)
        'remove_outlier_rows_iqr': 18,
        'cap_outliers_iqr': 19,
        'remove_outlier_rows_zscore': 20,
    }
    return priority_map.get(action_type.lower(), 999)

# --------------------------------------------------------------------------
# Main Function to Apply Cleaning Plan
# --------------------------------------------------------------------------

def apply_cleaning_plan(df, cleaning_plan):
    """
    Applies a list of cleaning suggestions to a pandas DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame to clean.
        cleaning_plan (list): A list of suggestion objects from the AI agent.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: The cleaned DataFrame.
            - list: A log of the cleaning actions performed.
    """
    logger = ChangeLogger()
    cleaned_df = df.copy()

    # Sort cleaning plan by priority
    sorted_plan = sorted(cleaning_plan, key=lambda x: get_operation_priority(x.get('action_type', '')))

    action_map = {
        # Missing Value Handling
        'fill_with_mean': fill_with_mean,
        'fill_with_median': fill_with_median,
        'fill_with_mode': fill_with_mode,
        'fill_with_constant': fill_with_constant,
        'drop_missing_rows': drop_missing_rows,
        'fill_forward': fill_forward,
        'fill_backward': fill_backward,
        # Duplicate Handling
        'drop_duplicate_rows': drop_duplicate_rows,
        # Outlier Handling
        'remove_outlier_rows_iqr': remove_outlier_rows_iqr,
        'cap_outliers_iqr': cap_outliers_iqr,
        'remove_outlier_rows_zscore': remove_outlier_rows_zscore,
        # Data Type & Format Standardization
        'convert_to_integer': convert_to_integer,
        'convert_to_numeric': convert_to_numeric,
        'convert_to_datetime': convert_to_datetime,
        'convert_to_string': convert_to_string,
        'strip_currency_and_convert': strip_currency_and_convert,
        # Label Normalization & Text Cleaning
        'map_values': map_values,
        'normalize_values': normalize_values,
        'change_text_case': change_text_case,
        'strip_whitespace': strip_whitespace,
    }

    for suggestion in sorted_plan:
        action_type = suggestion.get('action_type', '').lower()
        column = suggestion.get('column_name')
        params = suggestion.get('params', {})

        try:
            if action_type in action_map:
                func = action_map[action_type]
                
                before_df = cleaned_df.copy()

                # Prepare arguments for the function
                func_args = {'df': cleaned_df}
                
                # Add column if present and not 'all'
                if column and column != 'all':
                    func_args['column'] = column
                
                # Special handling for functions that don't take a column
                if action_type == 'drop_duplicate_rows':
                    if 'column' in func_args:
                        del func_args['column']
                
                # Add parameters if present
                if params:
                    # Get the function's signature
                    sig = inspect.signature(func)
                    # Filter params to only include what the function accepts
                    filtered_params = {k: v for k, v in params.items() if k in sig.parameters}
                    func_args.update(filtered_params)

                # Call the function and log the result
                message = func(**func_args)
                logger.log_change(action_type, column, message, before_df, cleaned_df)
            else:
                logger.log_change("warning", None, f"Unknown action_type: '{action_type}'", cleaned_df, cleaned_df)
        
        except Exception as e:
            logger.log_change("error", column, f"Failed to apply '{action_type}': {str(e)}", cleaned_df, cleaned_df)

    return cleaned_df, logger.logs
