"""
ML Pipeline Module
High-level interface for the complete ML data preparation pipeline.
"""

from backend.ml.ml_profiler import profile_for_ml
from backend.ml.ml_agent import generate_ml_plan
from backend.ml.ml_processing import prepare_ml_data
import json


def execute_ml_pipeline(cleaned_file_path, target_column, output_path):
    """
    Executes the complete ML preparation pipeline from start to finish.

    This function serves as the main entry point for the ML preparation process.
    It orchestrates the profiling, plan generation, and data processing steps,
    and saves the final ML-ready dataset.

    Args:
        cleaned_file_path (str): The path to the cleaned input CSV file.
        target_column (str): The name of the target variable for the ML model.
        output_path (str): The path where the final ML-ready CSV file will be saved.

    Returns:
        dict: A dictionary containing the results of the pipeline execution,
              including success status, file path, metadata, and logs.
    """
    try:
        # Step 1: Profile the cleaned data for ML
        print(f"Step 1: Profiling data for ML with target: {target_column}")
        ml_profile = profile_for_ml(cleaned_file_path, target_column)
        
        # Step 2: Generate ML preparation plan using AI
        print("Step 2: Generating ML preparation plan")
        ml_plan = generate_ml_plan(ml_profile)
        
        # Step 3: Apply ML preparation
        print("Step 3: Applying ML transformations")
        ml_ready_df, processing_log, metadata = prepare_ml_data(
            cleaned_file_path, 
            target_column, 
            ml_plan
        )
        
        # Step 4: Save ML-ready data
        print(f"Step 4: Saving ML-ready data to {output_path}")
        ml_ready_df.to_csv(output_path, index=False)
        
        # Compile results
        results = {
            'success': True,
            'file_path': output_path,
            'metadata': metadata,
            'processing_log': processing_log,
            'ml_profile_summary': ml_profile['summary'],
            'ml_plan_summary': {
                'total_steps': len(ml_plan.get('preparation_steps', [])),
                'final_feature_count': ml_plan.get('final_feature_count', 0),
                'recommended_algorithms': ml_plan.get('recommended_algorithms', [])
            }
        }
        
        return results
    
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'error_type': type(e).__name__
        }


def get_target_suggestions(cleaned_file_path):
    """
    Analyzes a cleaned data file and suggests potential target columns for ML.

    This function inspects the columns of a dataset and provides heuristic-based
    suggestions for which columns might be suitable as a target for classification
    or regression tasks.

    Args:
        cleaned_file_path (str): The path to the cleaned CSV file.

    Returns:
        dict: A dictionary containing a list of the top 5 suggested target columns,
              each with details and a reason for the suggestion.
    """
    import pandas as pd
    
    try:
        df = pd.read_csv(cleaned_file_path)
        suggestions = []
        
        for col in df.columns:
            col_info = {
                'column': col,
                'dtype': str(df[col].dtype),
                'unique_values': int(df[col].nunique()),
                'null_percentage': round((df[col].isnull().sum() / len(df)) * 100, 2)
            }
            
            # Determine if this could be a good target
            is_candidate = False
            reason = []
            task_type = None
            
            # Check for classification targets
            if df[col].nunique() <= 20 and df[col].nunique() >= 2:
                is_candidate = True
                task_type = 'classification'
                reason.append(f"Has {df[col].nunique()} classes - suitable for classification")
            
            # Check for regression targets
            if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 20:
                is_candidate = True
                task_type = 'regression'
                reason.append("Continuous numeric variable - suitable for regression")
            
            # Penalize high missing values
            if col_info['null_percentage'] > 10:
                reason.append(f"Warning: {col_info['null_percentage']}% missing values")
            
            # Add to suggestions if it's a candidate
            if is_candidate:
                col_info['is_candidate'] = True
                col_info['task_type'] = task_type
                col_info['reason'] = ' | '.join(reason)
                suggestions.append(col_info)
        
        # Sort by suitability (fewer nulls, reasonable unique values)
        suggestions.sort(key=lambda x: (x['null_percentage'], abs(x['unique_values'] - 10)))
        
        return {
            'success': True,
            'suggestions': suggestions[:5],  # Return top 5 suggestions
            'total_columns': len(df.columns)
        }
    
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }


def preview_ml_plan(cleaned_file_path, target_column):
    """
    Generates a preview of the ML preparation plan without executing it.

    This is useful for showing users the proposed transformations before they are
    applied. It profiles the data, generates a plan, and returns a summary.

    Args:
        cleaned_file_path (str): The path to the cleaned CSV file.
        target_column (str): The name of the target variable.

    Returns:
        dict: A dictionary containing a detailed preview of the ML preparation plan.
    """
    try:
        # Profile the data
        ml_profile = profile_for_ml(cleaned_file_path, target_column)
        
        # Generate plan
        ml_plan = generate_ml_plan(ml_profile)
        
        # Format for preview
        preview = {
            'success': True,
            'target_column': target_column,
            'task_type': ml_profile['dataset_info']['task_type'],
            'current_features': ml_profile['summary']['useful_features'],
            'estimated_final_features': ml_plan.get('final_feature_count', 0),
            'preparation_steps': ml_plan.get('preparation_steps', []),
            'recommended_algorithms': ml_plan.get('recommended_algorithms', []),
            'feature_importance_top_5': dict(
                sorted(
                    ml_profile.get('feature_importance', {}).items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
            )
        }
        
        return preview
    
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }
