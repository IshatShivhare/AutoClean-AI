"""
This module acts as an agent for interacting with the Google Generative AI model.

It provides functions to send data analysis summaries and schemas to the AI
to get suggestions for data cleaning and flattening of semi-structured data.
The agent is responsible for formatting the prompts, sending the requests,
and parsing the AI's responses.
"""
import os
import json
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
from backend.core.profiler import profile_data

load_dotenv()


def send_to_google_ai(analysis_json):
    """
    Sends a data analysis summary to the Google AI model to get cleaning suggestions.

    This function constructs a detailed prompt for the AI, including the data profile
    and instructions for generating a structured JSON response with cleaning actions.

    Args:
        analysis_json (dict): A dictionary containing the summary of the data analysis,
                              including file-level and column-level statistics.

    Returns:
        str: A JSON string representing a list of cleaning suggestions from the AI.
             Returns an error message string if an exception occurs.
    """
    try:
        # Configure the generative AI model with the API key
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set.")
        
        genai.configure(api_key=api_key)
        
        model = genai.GenerativeModel('gemini-2.5-flash')

        analysis_json_for_prompt = json.dumps(analysis_json, indent=2)

        prompt = f"""
You are an expert data cleaning specialist AI. Your task is to analyze a structured JSON summary of a dataset and generate a list of actionable cleaning suggestions, including alternative options for each action.

**Input Data Summary:**
```json
{analysis_json_for_prompt}
```

**Instructions:**

Your Instructions:
1. Analyze Global Properties: First, examine the file_summary. If duplicate_rows > 0, your first suggestion must be to remove them.
2. Analyze Column Properties: Iterate through each column in column_analysis to identify issues.
3. Generate Structured Output: For each identified issue, create a JSON object with the precise structure defined below.

**Output Format Requirement:**
Your response MUST be a single, valid JSON list of objects. Each object represents one cleaning action and must contain exactly these six keys:

1. "column_name": The string name of the column. Use "all" for dataset-wide actions.

2. "problem": A short, clear string describing the data quality issue.

3. "action_type": A machine-readable, uppercase string for the specific action to be performed. Choose from:
   - Missing Value Handling: FILL_WITH_MEAN, FILL_WITH_MEDIAN, FILL_WITH_MODE, FILL_WITH_CONSTANT, DROP_MISSING_ROWS, FILL_FORWARD, FILL_BACKWARD
   - Duplicate Handling: DROP_DUPLICATE_ROWS
   - Outlier Handling: REMOVE_OUTLIER_ROWS_IQR, CAP_OUTLIERS_IQR, REMOVE_OUTLIER_ROWS_ZSCORE
   - Data Type & Format: CONVERT_TO_INTEGER, CONVERT_TO_NUMERIC, CONVERT_TO_DATETIME, CONVERT_TO_STRING, STRIP_CURRENCY_AND_CONVERT
   - Label Normalization: MAP_VALUES, NORMALIZE_VALUES, CHANGE_TEXT_CASE, STRIP_WHITESPACE

4. "recommendation": Your single best suggestion (lowercase version of action_type, e.g., "fill_with_median").

5. "options": A list of strings representing alternative actions (lowercase action_types).

6. "reasoning": A concise string explaining why you chose your recommendation.

7. "params": An object containing parameters needed for the action. THIS IS CRITICAL for label normalization actions:

**Parameter Format for Each Action Type:**

For MAP_VALUES or NORMALIZE_VALUES - Standardizing inconsistent values:
```json
{{
  "column_name": "Country",
  "problem": "Inconsistent country names (USA, U.S.A, United States all mean the same)",
  "action_type": "MAP_VALUES",
  "recommendation": "map_values",
  "options": ["normalize_values"],
  "reasoning": "Multiple variations of the same country names need to be standardized.",
  "params": {{
    "mapping": {{
      "USA": "United States",
      "U.S.A": "United States",
      "U.S.A.": "United States",
      "CA": "Canada",
      "Mex": "Mexico"
    }}
  }}
}}
```

For CHANGE_TEXT_CASE:
```json
{{
  "params": {{
    "case": "lower"
  }}
}}
```

For FILL_WITH_CONSTANT:
```json
{{
  "params": {{
    "constant": 0
  }}
}}
```

For REMOVE_OUTLIER_ROWS_ZSCORE:
```json
{{
  "params": {{
    "threshold": 3
  }}
}}
```

**IMPORTANT RULES FOR LABEL NORMALIZATION:**

1. When you see columns with unique_values that have variations of the same thing (like "USA", "U.S.A", "United States"), ALWAYS suggest MAP_VALUES or NORMALIZE_VALUES.

2. The "mapping" parameter MUST be a dictionary where:
   - Keys are the ACTUAL values found in the unique_values list
   - Values are the standardized form you want

3. Look for patterns like:
   - Different abbreviations: USA, U.S.A, US
   - Capitalization differences: canada, Canada, CANADA
   - Spelling variations: colour/color
   - Extra spaces or punctuation

4. For actions that don't need parameters (like DROP_DUPLICATE_ROWS), use an empty params object: "params": {{}}.

**Example Complete Output:**
```json
[
  {{
    "column_name": "all",
    "problem": "Duplicate records found",
    "action_type": "DROP_DUPLICATE_ROWS",
    "recommendation": "drop_duplicate_rows",
    "options": [],
    "reasoning": "Duplicate data skews analytical results and can bias machine learning models.",
    "params": {{}}
  }},
  {{
    "column_name": "Country",
    "problem": "Multiple variations of country names (USA, U.S.A, United States, CA, Canada)",
    "action_type": "MAP_VALUES",
    "recommendation": "map_values",
    "options": ["normalize_values", "change_text_case"],
    "reasoning": "Standardizing country names ensures consistency and prevents grouping errors.",
    "params": {{
      "mapping": {{
        "USA": "United States",
        "U.S.A": "United States",
        "U.S.A.": "United States",
        "CA": "Canada"
      }}
    }}
  }},
  {{
    "column_name": "age",
    "problem": "150 missing values (15.0%)",
    "action_type": "FILL_WITH_MEDIAN",
    "recommendation": "fill_with_median",
    "options": ["fill_with_mean", "fill_with_mode", "drop_missing_rows"],
    "reasoning": "The presence of extreme outliers (max value of 999.0) makes the median a more robust measure than the mean.",
    "params": {{}}
  }}
]
```

CRITICAL: Your entire response must be ONLY the JSON array, with no additional text, markdown formatting, or explanation. Start with [ and end with ].
"""
        
        prompt_chars = len(prompt)
        prompt_tokens = prompt_chars // 4
        print(f"Profile size sent to Gemini: ~{prompt_chars} chars (~{prompt_tokens} estimated tokens)")
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred: {e}"

def get_cleaning_suggestions(analysis_json):
    """
    Gets cleaning suggestions from the AI.
    """
    return send_to_google_ai(analysis_json)

def get_flattening_suggestion(schema):
    """
    Sends a data schema to the Google AI model to get a suggestion for a record path.

    This function is used for semi-structured data (JSON, XML). It asks the AI
    to identify the most likely path to a list of records that can be flattened
    into a tabular format.

    Args:
        schema (dict): A dictionary representing the schema of the semi-structured file.

    Returns:
        str: The AI's suggested record path for flattening (e.g., "root.results").
             Returns an error message string if an exception occurs.
    """
    try:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set.")
        
        genai.configure(api_key=api_key)
        
        model = genai.GenerativeModel('gemini-2.5-flash')

        schema_for_prompt = json.dumps(schema, indent=2)

        prompt = f"""
You are an expert data engineer. Your task is to analyze the schema of a nested JSON or XML file and identify the most likely path to a list of records that should be flattened into a table.

**Input Schema:**
```json
{schema_for_prompt}
```

**Instructions:**
1.  Analyze the schema to find a key that represents a list of repeating objects. This is usually the main data array.
2.  Your answer should be the full path to that key, using dot notation (e.g., "root.results").
3.  If there are multiple potential paths, choose the one that seems to contain the most detailed records.
4.  Your entire response MUST be ONLY the path string, with no additional text, markdown, or explanation.

**Example:**
If the schema represents a structure like `{{"results": [{{"id": 1}}, {{"id": 2}}]}}`, the correct output is "root.results".

**CRITICAL:** Respond with only the path.
"""
        
        response = model.generate_content(prompt)
        # Clean up the response to ensure it's just the path
        return response.text.strip().replace('"', '')
    except Exception as e:
        return f"An error occurred: {e}"

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python agent.py <path_to_file>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    try:
        print(f"Profiling and getting AI suggestions for: {input_file}")
        analysis_json = profile_data(input_file)
        cleaning_suggestions = get_cleaning_suggestions(analysis_json)
        print("\n--- AI Cleaning Suggestions ---")
        print(cleaning_suggestions)
    except Exception as e:
        print(f"Error: {e}")

