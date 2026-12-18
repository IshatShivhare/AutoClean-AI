"""
ML Profiler Module
Analyzes cleaned data to identify column types, relationships, and ML preparation requirements.
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder


def detect_column_type(series, target_col=None):
    """
    Detects the semantic type of a DataFrame column for ML processing.

    This function analyzes a column to determine if it's a target, identifier,
    numeric, categorical, datetime, or boolean, and suggests appropriate
    preprocessing steps like encoding or scaling.

    Args:
        series (pd.Series): The DataFrame column to analyze.
        target_col (str, optional): The name of the target column, to be handled
                                  specially. Defaults to None.

    Returns:
        dict: A dictionary containing detailed information about the column's
              type, usefulness for ML, and suggested transformations.
    """
    col_info = {
        'name': series.name,
        'dtype': str(series.dtype),
        'nunique': series.nunique(),
        'null_count': series.isnull().sum(),
        'null_percentage': (series.isnull().sum() / len(series)) * 100
    }
    
    # Skip if it's the target column
    if series.name == target_col:
        col_info['ml_type'] = 'target'
        col_info['is_useful'] = True
        
        # Determine if classification or regression target
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 20:
            col_info['task_type'] = 'regression'
        else:
            col_info['task_type'] = 'classification'
        
        return col_info
    
    # Check if column has too many nulls (>50%)
    if col_info['null_percentage'] > 50:
        col_info['ml_type'] = 'high_missing'
        col_info['is_useful'] = False
        col_info['reason'] = 'Too many missing values (>50%)'
        return col_info
    
    # Check if column has only one unique value
    if col_info['nunique'] <= 1:
        col_info['ml_type'] = 'constant'
        col_info['is_useful'] = False
        col_info['reason'] = 'Constant or single value column'
        return col_info
    
    # Detect ID-like columns
    if series.nunique() == len(series) or series.nunique() / len(series) > 0.95:
        # Check column name patterns
        name_lower = series.name.lower()
        if any(id_pattern in name_lower for id_pattern in ['id', 'index', 'key', 'uuid', 'guid']):
            col_info['ml_type'] = 'identifier'
            col_info['is_useful'] = False
            col_info['reason'] = 'Appears to be an identifier column'
            return col_info
    
    # Numeric columns
    if pd.api.types.is_numeric_dtype(series):
        col_info['ml_type'] = 'numeric'
        col_info['is_useful'] = True
        col_info['stats'] = {
            'min': float(series.min()),
            'max': float(series.max()),
            'mean': float(series.mean()),
            'median': float(series.median()),
            'std': float(series.std())
        }
        
        # Check if numeric is actually categorical (few unique values)
        if col_info['nunique'] <= 10:
            col_info['ml_type'] = 'numeric_categorical'
            col_info['encoding_suggestion'] = 'label_encoding'
        else:
            col_info['requires_scaling'] = True
            col_info['scaling_suggestion'] = 'standardization'
        
    # Categorical columns
    elif pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
        col_info['ml_type'] = 'categorical'
        col_info['is_useful'] = True
        col_info['sample_values'] = series.value_counts().head(5).to_dict()
        
        # Determine encoding strategy
        if col_info['nunique'] == 2:
            col_info['encoding_suggestion'] = 'label_encoding'
        elif col_info['nunique'] <= 10:
            col_info['encoding_suggestion'] = 'one_hot_encoding'
        elif col_info['nunique'] <= 50:
            col_info['encoding_suggestion'] = 'label_encoding'
        else:
            col_info['encoding_suggestion'] = 'target_encoding'
            col_info['warning'] = 'High cardinality - consider feature engineering'
    
    # Datetime columns
    elif pd.api.types.is_datetime64_any_dtype(series):
        col_info['ml_type'] = 'datetime'
        col_info['is_useful'] = True
        col_info['feature_engineering'] = 'extract_temporal_features'
        col_info['suggestions'] = ['year', 'month', 'day', 'dayofweek', 'quarter']
    
    # Boolean columns
    elif pd.api.types.is_bool_dtype(series):
        col_info['ml_type'] = 'boolean'
        col_info['is_useful'] = True
        col_info['encoding_suggestion'] = 'binary_encoding'
    
    else:
        col_info['ml_type'] = 'unknown'
        col_info['is_useful'] = False
        col_info['reason'] = 'Unable to determine appropriate type'
    
    return col_info


def calculate_feature_importance(df, target_col, task_type):
    """
    Calculates feature importance using mutual information.

    This method is model-agnostic and works for both classification and regression
    tasks. It handles categorical features by temporarily label encoding them.

    Args:
        df (pd.DataFrame): The DataFrame containing features and the target.
        target_col (str): The name of the target column.
        task_type (str): The type of ML task ('classification' or 'regression').

    Returns:
        dict: A dictionary mapping feature names to their normalized importance scores.
    """
    try:
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Handle missing values in target
        if y.isnull().any():
            valid_idx = ~y.isnull()
            X = X[valid_idx]
            y = y[valid_idx]
        
        # Encode categorical variables temporarily for importance calculation
        X_encoded = X.copy()
        for col in X_encoded.select_dtypes(include=['object', 'category']).columns:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
        
        # Fill any remaining NaN values
        X_encoded = X_encoded.fillna(X_encoded.mean())
        
        # Calculate mutual information
        if task_type == 'classification':
            # Encode target for classification
            if not pd.api.types.is_numeric_dtype(y):
                le_target = LabelEncoder()
                y_encoded = le_target.fit_transform(y.astype(str))
            else:
                y_encoded = y
            
            mi_scores = mutual_info_classif(X_encoded, y_encoded, random_state=42)
        else:
            mi_scores = mutual_info_regression(X_encoded, y, random_state=42)
        
        # Create importance dictionary
        importance_dict = dict(zip(X.columns, mi_scores))
        
        # Normalize scores to 0-1 range
        max_score = max(importance_dict.values()) if importance_dict else 1
        if max_score > 0:
            importance_dict = {k: v/max_score for k, v in importance_dict.items()}
        
        return importance_dict
    
    except Exception as e:
        print(f"Error calculating feature importance: {str(e)}")
        return {}


def profile_for_ml(file_path, target_col):
    """
    Profiles a cleaned dataset to generate a comprehensive ML preparation plan.

    This is the main function of the module. It loads a cleaned dataset, analyzes
    each column to determine its ML type and required transformations, calculates
    feature importance, and compiles all this information into a structured
    profile.

    Args:
        file_path (str): The path to the cleaned CSV file.
        target_col (str): The name of the target column for the ML task.

    Returns:
        dict: A dictionary containing the complete ML profile, including dataset
              info, column-level analysis, feature importance, and ML recommendations.
    """
    # Load data
    df = pd.read_csv(file_path)
    
    # Basic dataset info
    profile = {
        'dataset_info': {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'target_column': target_col,
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
        },
        'columns': {},
        'feature_importance': {},
        'ml_recommendations': {
            'columns_to_drop': [],
            'columns_to_encode': [],
            'columns_to_scale': [],
            'feature_engineering': []
        }
    }
    
    # Analyze each column
    for col in df.columns:
        col_profile = detect_column_type(df[col], target_col)
        profile['columns'][col] = col_profile
        
        # Build recommendations
        if not col_profile.get('is_useful', False) and col != target_col:
            profile['ml_recommendations']['columns_to_drop'].append({
                'column': col,
                'reason': col_profile.get('reason', 'Not useful for ML')
            })
        
        elif col_profile.get('encoding_suggestion'):
            profile['ml_recommendations']['columns_to_encode'].append({
                'column': col,
                'method': col_profile['encoding_suggestion'],
                'cardinality': col_profile['nunique']
            })
        
        elif col_profile.get('requires_scaling'):
            profile['ml_recommendations']['columns_to_scale'].append({
                'column': col,
                'method': col_profile.get('scaling_suggestion', 'standardization')
            })
        
        elif col_profile.get('feature_engineering'):
            profile['ml_recommendations']['feature_engineering'].append({
                'column': col,
                'type': col_profile['ml_type'],
                'suggestions': col_profile.get('suggestions', [])
            })
    
    # Determine task type from target
    target_info = profile['columns'][target_col]
    task_type = target_info.get('task_type', 'classification')
    profile['dataset_info']['task_type'] = task_type
    
    # Calculate feature importance
    useful_features = [col for col in df.columns 
                      if profile['columns'][col].get('is_useful', False) 
                      and col != target_col]
    
    if useful_features:
        profile['feature_importance'] = calculate_feature_importance(
            df[useful_features + [target_col]], 
            target_col, 
            task_type
        )
    
    # Add summary statistics
    profile['summary'] = {
        'total_features': len(df.columns) - 1,  # Excluding target
        'useful_features': len(useful_features),
        'features_to_drop': len(profile['ml_recommendations']['columns_to_drop']),
        'features_to_encode': len(profile['ml_recommendations']['columns_to_encode']),
        'features_to_scale': len(profile['ml_recommendations']['columns_to_scale']),
        'task_type': task_type
    }
    
    return profile
