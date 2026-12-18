"""
ML Processor Module
Applies ML preparation plan to transform data into ML-ready format.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import json


class MLProcessor:
    """
    A class to process a DataFrame according to a machine learning preparation plan.

    This class encapsulates the logic for applying various data transformations,
    such as dropping columns, handling missing values, feature engineering,
    encoding, and scaling. It also logs each action for traceability.
    """
    
    def __init__(self, df, target_col):
        """
        Initializes the MLProcessor.

        Args:
            df (pd.DataFrame): The input DataFrame to be processed.
            target_col (str): The name of the target column, which should be
                              excluded from certain transformations.
        """
        self.df = df.copy()
        self.target_col = target_col
        self.log = []
        self.encoders = {}
        self.scalers = {}
        
    def log_action(self, action, details):
        """
        Logs a processing action.

        Args:
            action (str): The type of action performed (e.g., 'DROP_COLUMNS').
            details (dict): A dictionary with details about the action.
        """
        self.log.append({
            'action': action,
            'details': details
        })
    
    def drop_columns(self, columns):
        """
        Drops specified columns from the DataFrame.

        Args:
            columns (list): A list of column names to drop.
        """
        existing_cols = [col for col in columns if col in self.df.columns]
        if existing_cols:
            self.df.drop(columns=existing_cols, inplace=True)
            self.log_action('DROP_COLUMNS', {
                'columns': existing_cols,
                'remaining_columns': len(self.df.columns)
            })
    
    def handle_missing(self, columns, strategy='median_mode'):
        """
        Handles missing values in the specified columns using a given strategy.

        For numeric columns, it can use mean, median, or mode. For categorical
        columns, it always uses the mode.

        Args:
            columns (list): The columns to impute.
            strategy (str): The imputation strategy ('median_mode', 'mean').
        """
        for col in columns:
            if col not in self.df.columns or col == self.target_col:
                continue
            
            missing_before = self.df[col].isnull().sum()
            if missing_before == 0:
                continue
            
            # Determine imputation strategy based on column type
            if pd.api.types.is_numeric_dtype(self.df[col]):
                if strategy == 'median_mode':
                    fill_value = self.df[col].median()
                    strategy_used = 'median'
                elif strategy == 'mean':
                    fill_value = self.df[col].mean()
                    strategy_used = 'mean'
                else:
                    fill_value = self.df[col].mode()[0] if not self.df[col].mode().empty else 0
                    strategy_used = 'mode'
            else:
                # For categorical, use mode
                fill_value = self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown'
                strategy_used = 'mode'
            
            self.df[col].fillna(fill_value, inplace=True)
            
            self.log_action('HANDLE_MISSING', {
                'column': col,
                'missing_before': int(missing_before),
                'strategy': strategy_used,
                'fill_value': str(fill_value)
            })
    
    def extract_datetime_features(self, column, features=None):
        """
        Extracts temporal features from a datetime column.

        Converts the column to datetime objects and extracts features like year,
        month, day, etc. The original datetime column is dropped.

        Args:
            column (str): The name of the datetime column.
            features (list, optional): A list of specific features to extract.
                                     Defaults to a standard set.
        """
        if column not in self.df.columns:
            return
        
        # Convert to datetime if not already
        try:
            self.df[column] = pd.to_datetime(self.df[column], errors='coerce')
        except:
            self.log_action('FEATURE_ENGINEERING', {
                'column': column,
                'status': 'failed',
                'reason': 'Unable to convert to datetime'
            })
            return
        
        if features is None:
            features = ['year', 'month', 'day', 'dayofweek', 'quarter']
        
        extracted = []
        for feature in features:
            try:
                if feature == 'year':
                    self.df[f'{column}_year'] = self.df[column].dt.year
                    extracted.append('year')
                elif feature == 'month':
                    self.df[f'{column}_month'] = self.df[column].dt.month
                    extracted.append('month')
                elif feature == 'day':
                    self.df[f'{column}_day'] = self.df[column].dt.day
                    extracted.append('day')
                elif feature == 'dayofweek':
                    self.df[f'{column}_dayofweek'] = self.df[column].dt.dayofweek
                    extracted.append('dayofweek')
                elif feature == 'quarter':
                    self.df[f'{column}_quarter'] = self.df[column].dt.quarter
                    extracted.append('quarter')
                elif feature == 'is_weekend':
                    self.df[f'{column}_is_weekend'] = (self.df[column].dt.dayofweek >= 5).astype(int)
                    extracted.append('is_weekend')
            except:
                continue
        
        # Drop original datetime column
        self.df.drop(columns=[column], inplace=True)
        
        self.log_action('FEATURE_ENGINEERING', {
            'column': column,
            'type': 'datetime_extraction',
            'features_extracted': extracted
        })
    
    def encode_categorical(self, column, method='label_encoding'):
        """
        Encodes a categorical column using the specified method.

        Supports label encoding, one-hot encoding, and binary encoding.

        Args:
            column (str): The name of the categorical column to encode.
            method (str): The encoding method to use ('label_encoding',
                          'one_hot_encoding', 'binary_encoding').
        """
        if column not in self.df.columns or column == self.target_col:
            return
        
        if method == 'label_encoding':
            le = LabelEncoder()
            # Handle any missing values first
            self.df[column] = self.df[column].fillna('Missing')
            self.df[column] = le.fit_transform(self.df[column].astype(str))
            self.encoders[column] = le
            
            # Create a sample mapping for the log
            sample_mapping = dict(zip(le.classes_[:5], le.transform(le.classes_[:5])))
            
            self.log_action('ENCODE_CATEGORICAL', {
                'column': column,
                'method': 'label_encoding',
                'classes': len(le.classes_),
                'sample_mapping': {k: int(v) for k, v in sample_mapping.items()}
            })
        
        elif method == 'one_hot_encoding':
            # Handle missing values
            self.df[column] = self.df[column].fillna('Missing')
            
            # Get dummies
            unique_values_count = self.df[column].nunique()
            dummies = pd.get_dummies(self.df[column], prefix=column, drop_first=False)
            
            # Drop original column and concatenate dummies
            self.df.drop(columns=[column], inplace=True)
            self.df = pd.concat([self.df, dummies], axis=1)
            
            self.log_action('ENCODE_CATEGORICAL', {
                'column': column,
                'method': 'one_hot_encoding',
                'unique_values': int(unique_values_count),
                'new_columns': len(dummies.columns),
                'dummy_columns': list(dummies.columns)
            })
        
        elif method == 'binary_encoding':
            # Simple 0/1 encoding for binary variables
            self.df[column] = self.df[column].fillna(self.df[column].mode()[0])
            unique_vals = self.df[column].unique()
            if len(unique_vals) == 2:
                self.df[column] = (self.df[column] == unique_vals[0]).astype(int)
                
                self.log_action('ENCODE_CATEGORICAL', {
                    'column': column,
                    'method': 'binary_encoding',
                    'mapping': {str(unique_vals[0]): 1, str(unique_vals[1]): 0}
                })
    
    def scale_numeric(self, columns, method='standardization'):
        """
        Scales numeric columns using the specified method.

        Supports standardization (StandardScaler), normalization (MinMaxScaler),
        and robust scaling (RobustScaler).

        Args:
            columns (list): A list of numeric column names to scale.
            method (str): The scaling method ('standardization', 'normalization', 'robust').
        """
        existing_cols = [col for col in columns if col in self.df.columns and col != self.target_col]
        if not existing_cols:
            return
        
        # Choose scaler
        if method == 'standardization':
            scaler = StandardScaler()
            method_name = 'StandardScaler'
        elif method == 'normalization':
            scaler = MinMaxScaler()
            method_name = 'MinMaxScaler'
        elif method == 'robust':
            scaler = RobustScaler()
            method_name = 'RobustScaler'
        else:
            scaler = StandardScaler()
            method_name = 'StandardScaler'
        
        # Fit and transform
        self.df[existing_cols] = scaler.fit_transform(self.df[existing_cols])
        self.scalers['numeric_scaler'] = scaler
        
        self.log_action('SCALE_NUMERIC', {
            'columns': existing_cols,
            'method': method_name,
            'count': len(existing_cols)
        })
    
    def process_step(self, step):
        """
        Processes a single step from the ML preparation plan.

        This function acts as a dispatcher, calling the appropriate processing
        method based on the 'action_type' in the step.

        Args:
            step (dict): A dictionary describing the processing step, including
                         action_type, columns, method, and parameters.
        """
        action_type = step['action_type']
        columns = step.get('columns', [])
        method = step.get('method', '')
        parameters = step.get('parameters', {})
        
        if action_type == 'DROP_COLUMNS':
            self.drop_columns(columns)
        
        elif action_type == 'HANDLE_MISSING':
            strategy = parameters.get('strategy', 'median_mode')
            self.handle_missing(columns, strategy)
        
        elif action_type == 'FEATURE_ENGINEERING':
            if method == 'extract_datetime_features':
                for col in columns:
                    features = parameters.get('features', None)
                    self.extract_datetime_features(col, features)
        
        elif action_type == 'ENCODE_CATEGORICAL':
            for col in columns:
                self.encode_categorical(col, method)
        
        elif action_type == 'SCALE_NUMERIC':
            self.scale_numeric(columns, method)
    
    def get_processed_data(self):
        """
        Returns the processed DataFrame and the log of actions.

        Returns:
            tuple: A tuple containing the processed pandas DataFrame and the
                   list of log entries.
        """
        return self.df, self.log


def apply_ml_preparation(df, target_col, ml_plan):
    """
    Applies a full ML preparation plan to a DataFrame.

    This function initializes an `MLProcessor`, iterates through the steps in the
    plan, and returns the processed data along with logs and metadata.

    Args:
        df (pd.DataFrame): The input DataFrame.
        target_col (str): The name of the target column.
        ml_plan (dict): The ML preparation plan.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: The processed, ML-ready DataFrame.
            - list: A log of all processing actions.
            - dict: Metadata about the processing results.
    """
    processor = MLProcessor(df, target_col)
    
    # Process each step in order
    for step in ml_plan.get('preparation_steps', []):
        try:
            processor.process_step(step)
        except Exception as e:
            processor.log_action('ERROR', {
                'step': step['step_number'],
                'action': step['action_type'],
                'error': str(e)
            })
    
    # Get processed data
    processed_df, log = processor.get_processed_data()
    
    # Create metadata
    metadata = {
        'original_shape': df.shape,
        'final_shape': processed_df.shape,
        'target_column': target_col,
        'feature_columns': [col for col in processed_df.columns if col != target_col],
        'total_steps': len(ml_plan.get('preparation_steps', [])),
        'successful_steps': len([l for l in log if l['action'] != 'ERROR']),
        'errors': len([l for l in log if l['action'] == 'ERROR']),
        'recommended_algorithms': ml_plan.get('recommended_algorithms', []),
        'preprocessing_notes': ml_plan.get('preprocessing_notes', '')
    }
    
    return processed_df, log, metadata


def prepare_ml_data(file_path, target_col, ml_plan):
    """
    Loads a cleaned dataset and prepares it for machine learning.

    This is the main entry point for this module. It reads a CSV file, applies
    the ML preparation plan, and returns the results.

    Args:
        file_path (str): The path to the cleaned CSV file.
        target_col (str): The name of the target column.
        ml_plan (dict): The ML preparation plan.

    Returns:
        tuple: A tuple containing the ML-ready DataFrame, processing log, and metadata.
    """
    # Load cleaned data
    df = pd.read_csv(file_path)
    
    # Validate target column exists
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")
    
    # Apply ML preparation
    ml_ready_df, log, metadata = apply_ml_preparation(df, target_col, ml_plan)
    
    return ml_ready_df, log, metadata
