"""
ML Agent Module
Generates intelligent ML preparation plan using AI based on data profile.
"""

import json
import google.generativeai as genai
import dotenv
import os

dotenv.load_dotenv()

def send_to_ml_agent(ml_profile):
    """
    Sends an ML data profile to the Google AI model to generate an ML preparation plan.

    This function constructs a detailed prompt with the data profile and instructions
    for creating a structured JSON plan for feature engineering, encoding, and scaling.

    Args:
        ml_profile (dict): A dictionary containing the machine learning profile of the data.

    Returns:
        dict: A dictionary representing the AI-generated ML preparation plan.
    
    Raises:
        ValueError: If the GOOGLE_API_KEY is not set or if the AI returns invalid JSON.
    """
    # Configure Gemini API
    api_key = os.environ.get('GOOGLE_API_KEY')
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable not set")
    
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    # Create the prompt
    prompt = f"""
You are an expert ML engineer specializing in feature engineering and data preparation.

I have a cleaned dataset that needs to be prepared for machine learning. Below is the complete profile of the dataset:

{json.dumps(ml_profile, indent=2)}

Based on this profile, generate a comprehensive ML preparation plan. Your plan should be a JSON object with the following structure:

{{
  "preparation_steps": [
    {{
      "step_number": 1,
      "action_type": "DROP_COLUMNS" | "ENCODE_CATEGORICAL" | "SCALE_NUMERIC" | "FEATURE_ENGINEERING" | "HANDLE_MISSING",
      "columns": ["column_name1", "column_name2"],
      "method": "specific_method_name",
      "parameters": {{}},
      "reasoning": "Why this step is important"
    }}
  ],
  "final_feature_count": <estimated_number>,
  "recommended_algorithms": ["algorithm1", "algorithm2"],
  "preprocessing_notes": "Any additional considerations"
}}

IMPORTANT GUIDELINES:
1. **Feature Selection**: Use feature importance scores. Drop features with importance < 0.05 unless they have domain significance.
2. **Encoding Strategy**:
   - Binary/Boolean: Simple 0/1 encoding
   - Low cardinality (2-10 unique): One-hot encoding
   - Medium cardinality (11-50 unique): Label encoding
   - High cardinality (>50 unique): Consider target encoding or dropping
3. **Scaling**: 
   - Use StandardScaler for normally distributed features
   - Use MinMaxScaler for features with known bounds
   - Use RobustScaler if outliers are present
4. **Feature Engineering**:
   - Extract datetime features (year, month, day, dayofweek, quarter, is_weekend)
   - Create interaction features if relevant
5. **Missing Values**: Handle any remaining nulls before encoding/scaling
6. **Order of Operations**: 
   - Drop useless columns first
   - Handle missing values
   - Feature engineering
   - Encoding
   - Scaling (always last)

Provide ONLY the JSON object, no additional text or explanation.
"""
    
    # Generate response
    response = model.generate_content(prompt)
    response_text = response.text.strip()
    
    # Clean markdown code blocks if present
    if response_text.startswith('```json'):
        response_text = response_text[7:]
    if response_text.startswith('```'):
        response_text = response_text[3:]
    if response_text.endswith('```'):
        response_text = response_text[:-3]
    
    response_text = response_text.strip()
    
    # Parse and validate JSON
    try:
        ml_plan = json.loads(response_text)
        return ml_plan
    except json.JSONDecodeError as e:
        print(f"Failed to parse AI response: {e}")
        print(f"Response text: {response_text}")
        raise ValueError(f"AI returned invalid JSON: {str(e)}")


def generate_ml_plan(ml_profile):
    """
    Generates an ML preparation plan with a fallback to a rule-based system.

    It first attempts to get a plan from the AI agent. If that fails, it calls
    `generate_fallback_plan` to create a plan based on predefined rules.

    Args:
        ml_profile (dict): The ML data profile.

    Returns:
        dict: The generated ML preparation plan.
    """
    try:
        # Try to get AI-generated plan
        return send_to_ml_agent(ml_profile)
    except Exception as e:
        print(f"AI agent failed: {str(e)}. Falling back to rule-based plan.")
        return generate_fallback_plan(ml_profile)


def generate_fallback_plan(ml_profile):
    """
    Generates a rule-based ML preparation plan as a fallback if the AI agent fails.

    This function creates a structured plan based on a set of predefined rules for
    dropping columns, handling missing values, feature engineering, encoding, and scaling.

    Args:
        ml_profile (dict): The ML data profile.

    Returns:
        dict: A dictionary representing the rule-based ML preparation plan.
    """
    steps = []
    step_num = 1
    
    # Step 1: Drop useless columns
    if ml_profile['ml_recommendations']['columns_to_drop']:
        steps.append({
            'step_number': step_num,
            'action_type': 'DROP_COLUMNS',
            'columns': [col['column'] for col in ml_profile['ml_recommendations']['columns_to_drop']],
            'method': 'drop',
            'parameters': {},
            'reasoning': 'Remove columns that are not useful for ML (IDs, constants, high missing values)'
        })
        step_num += 1
    
    # Step 2: Handle remaining missing values
    columns_with_nulls = [
        col_name for col_name, col_info in ml_profile['columns'].items()
        if col_info.get('null_count', 0) > 0 and col_info.get('is_useful', False)
    ]
    
    if columns_with_nulls:
        steps.append({
            'step_number': step_num,
            'action_type': 'HANDLE_MISSING',
            'columns': columns_with_nulls,
            'method': 'impute',
            'parameters': {'strategy': 'median_mode'},
            'reasoning': 'Impute remaining missing values before encoding and scaling'
        })
        step_num += 1
    
    # Step 3: Feature engineering for datetime
    if ml_profile['ml_recommendations']['feature_engineering']:
        for fe_item in ml_profile['ml_recommendations']['feature_engineering']:
            steps.append({
                'step_number': step_num,
                'action_type': 'FEATURE_ENGINEERING',
                'columns': [fe_item['column']],
                'method': 'extract_datetime_features',
                'parameters': {'features': fe_item['suggestions']},
                'reasoning': 'Extract temporal features from datetime columns'
            })
            step_num += 1
    
    # Step 4: Encode categorical variables
    if ml_profile['ml_recommendations']['columns_to_encode']:
        for encode_item in ml_profile['ml_recommendations']['columns_to_encode']:
            steps.append({
                'step_number': step_num,
                'action_type': 'ENCODE_CATEGORICAL',
                'columns': [encode_item['column']],
                'method': encode_item['method'],
                'parameters': {},
                'reasoning': f'Encode categorical feature with {encode_item["cardinality"]} unique values'
            })
            step_num += 1
    
    # Step 5: Scale numeric features
    if ml_profile['ml_recommendations']['columns_to_scale']:
        numeric_cols = [item['column'] for item in ml_profile['ml_recommendations']['columns_to_scale']]
        steps.append({
            'step_number': step_num,
            'action_type': 'SCALE_NUMERIC',
            'columns': numeric_cols,
            'method': 'standardization',
            'parameters': {},
            'reasoning': 'Standardize numeric features for better model performance'
        })
        step_num += 1
    
    # Estimate final feature count
    useful_features_count = ml_profile['summary']['useful_features']
    
    # Calculate changes from feature engineering
    datetime_cols_to_transform = len(ml_profile['ml_recommendations']['feature_engineering'])
    datetime_features_added = sum(len(item['suggestions']) for item in ml_profile['ml_recommendations']['feature_engineering'])
    
    # Calculate changes from one-hot encoding
    ohe_items = [item for item in ml_profile['ml_recommendations']['columns_to_encode'] if item['method'] == 'one_hot_encoding']
    ohe_cols_to_transform = len(ohe_items)
    ohe_features_added = sum(item['cardinality'] for item in ohe_items)

    # Start with useful features, then adjust for transformations that change column count
    final_count = (useful_features_count 
                   - datetime_cols_to_transform + datetime_features_added
                   - ohe_cols_to_transform + ohe_features_added)
    
    # Determine recommended algorithms based on task type
    task_type = ml_profile['dataset_info']['task_type']
    if task_type == 'classification':
        algorithms = ['RandomForestClassifier', 'XGBoost', 'LogisticRegression']
    else:
        algorithms = ['RandomForestRegressor', 'XGBoost', 'LinearRegression']
    
    return {
        'preparation_steps': steps,
        'final_feature_count': final_count,
        'recommended_algorithms': algorithms,
        'preprocessing_notes': 'Rule-based preprocessing plan generated. All steps follow ML best practices.'
    }
