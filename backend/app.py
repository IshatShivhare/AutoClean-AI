from flask import Flask, render_template, request, jsonify, send_file, flash, redirect, url_for, session
"""
Main Flask application file for the AutoClean AI data processing tool.

This file sets up the Flask web server and defines the API endpoints for handling
file uploads, data profiling, cleaning, schema discovery, data flattening, and
machine learning preparation. It integrates with various backend modules to
perform these tasks.
"""
app = Flask(__name__, template_folder='../frontend/templates', static_folder='../frontend/static')
import os
import sys
import uuid
from werkzeug.utils import secure_filename
import pandas as pd
import json

# Add project root to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.core.profiler import profile_data
from backend.core.agent import send_to_google_ai, get_flattening_suggestion
from backend.core.cleaner import apply_cleaning_plan
from backend.core.discoverer import discover_schema
from backend.core.flattener import flatten_data
from backend.ml.ml_pipeline import execute_ml_pipeline, get_target_suggestions, preview_ml_plan
app.secret_key = 'your-secret-key-here'  # Change this to a random secret key

# Configuration
# Define upload folder relative to the backend directory
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'tsv', 'json', 'xml'}
MAX_FILE_SIZE = 200 * 1024 * 1024  # 200MB

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

def allowed_file(filename):
    """
    Check if the file extension is in the list of allowed extensions.

    Args:
        filename (str): The name of the file to check.

    Returns:
        bool: True if the file extension is allowed, False otherwise.
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_file_info(file_path):
    """
    Get information about an uploaded file.

    Args:
        file_path (str): The path to the file.

    Returns:
        dict: A dictionary containing the file's name, size, and extension.
    """
    file_size = os.path.getsize(file_path)
    file_name = os.path.basename(file_path)
    file_ext = os.path.splitext(file_name)[1].lower()
    
    return {
        'name': file_name,
        'size': file_size,
        'extension': file_ext
    }

def find_file_by_uuid(file_uuid):
    """
    Find a file in the upload folder by its UUID prefix.

    Args:
        file_uuid (str): The UUID prefix of the file to find.

    Returns:
        tuple: A tuple containing the full file path and the filename, or (None, None) if not found.
    """
    upload_folder = app.config['UPLOAD_FOLDER']
    for filename in os.listdir(upload_folder):
        if filename.startswith(f"{file_uuid}_"):
            return os.path.join(upload_folder, filename), filename
    return None, None

@app.route('/')
def index():
    """
    Render the home page.

    Returns:
        str: The rendered HTML of the index page.
    """
    return render_template('index.html')

@app.route('/about.html')
def about():
    """
    Render the about page.

    Returns:
        str: The rendered HTML of the about page.
    """
    return render_template('about.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Handle file uploads.

    This endpoint accepts a file via a POST request, saves it with a unique UUID,
    and then profiles it if it's tabular data or prepares it for schema discovery
    if it's semi-structured.

    Returns:
        Response: A JSON response indicating success or failure, along with
                  profiling data or file information.
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file selected'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Generate unique filename
            filename = secure_filename(file.filename)
            file_uuid = str(uuid.uuid4())
            unique_filename = f"{file_uuid}_{filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            # Save file
            file.save(file_path)

            file_ext = os.path.splitext(filename)[1].lower()

            # Process file based on type
            if file_ext in ['.csv', '.xlsx', '.xls', '.tsv']:
                # Existing flow for tabular data
                try:
                    result = profile_data(file_path)
                    result['file_id'] = file_uuid
                    result['info'] = get_file_info(file_path)
                    result['info']['name'] = filename
                    
                    return jsonify({
                        'success': True,
                        'message': 'File uploaded and profiled successfully!',
                        'data': result,
                        'file_type': 'tabular'
                    })
                except Exception as e:
                    return jsonify({
                        'success': False,
                        'error': f'File uploaded, but profiling failed: {str(e)}',
                        'file_id': file_uuid
                    }), 500
            elif file_ext in ['.json', '.xml']:
                # New flow for semi-structured data
                file_info = get_file_info(file_path)
                file_info['name'] = filename
                return jsonify({
                    'success': True,
                    'message': 'Semi-structured file uploaded successfully. Ready for schema discovery.',
                    'file_id': file_uuid,
                    'info': file_info,
                    'file_type': 'semi-structured'
                })
            else:
                return jsonify({'error': 'Unsupported file type after upload.'}), 400
        else:
            return jsonify({'error': 'File type not allowed'}), 400
            
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/download/<file_id>')
def download_file(file_id):
    """
    Download an uploaded file.

    Args:
        file_id (str): The UUID of the file to download.

    Returns:
        Response: The file as an attachment or a redirect to the home page on error.
    """
    try:
        file_path, _ = find_file_by_uuid(file_id)
        if file_path and os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        else:
            flash('File not found')
            return redirect(url_for('index'))
    except Exception as e:
        flash(f'Download failed: {str(e)}')
        return redirect(url_for('index'))

@app.route('/start-cleaning', methods=['POST'])
def start_cleaning():
    """
    Set the file ID in the session to begin the data cleaning process.

    This endpoint is called before redirecting to the data cleaning page.

    Returns:
        Response: A JSON response indicating success or failure.
    """
    data = request.get_json()
    file_id = data.get('file_id')
    if not file_id:
        return jsonify({'success': False, 'error': 'No file ID provided'}), 400
    
    # Verify file exists
    file_path, _ = find_file_by_uuid(file_id)
    if not file_path or not os.path.exists(file_path):
        return jsonify({'success': False, 'error': 'File not found'}), 404

    session['file_id'] = file_id
    return jsonify({'success': True})

@app.route('/delete/<file_id>', methods=['POST'])
def delete_file(file_id):
    """
    Delete an uploaded file.

    Args:
        file_id (str): The UUID of the file to delete.

    Returns:
        Response: A JSON response indicating success or failure.
    """
    try:
        file_path, _ = find_file_by_uuid(file_id)
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
            return jsonify({'success': True, 'message': 'File deleted successfully'})
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': f'Delete failed: {str(e)}'}), 500

@app.route('/data-cleaning')
def data_cleaning():
    """
    Render the data cleaning page.

    This page displays the file information and provides tools for data cleaning.
    It retrieves the file ID from the session.

    Returns:
        str: The rendered HTML of the data cleaning page or a redirect on error.
    """
    try:
        file_id = session.get('file_id')
        if not file_id:
            flash('No file selected for cleaning.')
            return redirect(url_for('index'))

        file_path, filename = find_file_by_uuid(file_id)
        if not file_path or not os.path.exists(file_path):
            flash('File not found')
            session.pop('file_id', None) # Clear invalid file_id from session
            return redirect(url_for('index'))
        
        file_info = get_file_info(file_path)
        
        # Extract original filename from the full filename (format: uuid_filename.ext)
        original_filename = '_'.join(filename.split('_')[1:])
        file_info['name'] = original_filename if original_filename else filename
        
        return render_template('data_cleaning.html', file_id=file_id, file_info=file_info)
    except Exception as e:
        flash(f'Error loading data cleaning page: {str(e)}')
        return redirect(url_for('index'))

@app.route('/api/file-preview/<file_id>')
def file_preview(file_id):
    """
    Provide a preview of a CSV file.

    This endpoint returns the first 10 rows of the specified file, along with
    metadata like column names, total rows, and file size.

    Args:
        file_id (str): The UUID of the file to preview.

    Returns:
        Response: A JSON response containing the file preview and metadata.
    """
    try:
        file_path, _ = find_file_by_uuid(file_id)
        if not file_path or not os.path.exists(file_path):
            return jsonify({'error': 'File not found'}), 404

        # Read the file
        df = pd.read_csv(file_path)
        
        # Get file info
        file_size = os.path.getsize(file_path)
        file_size_mb = round(file_size / (1024 * 1024), 2)
        
        # Get first 10 rows for preview
        preview_df = df.head(10)
        
        # Convert to records manually to avoid JSON serialization issues
        preview_data = []
        columns = df.columns.tolist()
        
        for _, row in preview_df.iterrows():
            record = {}
            for col in columns:
                value = row[col]
                
                # Handle different types of missing/null values
                if pd.isna(value):
                    record[col] = ''
                elif value is None:
                    record[col] = ''
                elif str(value).lower() in ['nan', 'none', 'null', '']:
                    record[col] = ''
                else:
                    # Convert to string and clean up
                    str_value = str(value)
                    if str_value.lower() in ['nan', 'none', 'null']:
                        record[col] = ''
                    else:
                        record[col] = str_value
            
            preview_data.append(record)
        
        # Additional validation to ensure JSON safety
        try:
            # Test JSON serialization
            import json
            json.dumps(preview_data)
        except Exception as json_error:
            print(f"JSON serialization error: {json_error}")
            # If there's still an issue, clean the data more aggressively
            cleaned_data = []
            for record in preview_data:
                cleaned_record = {}
                for key, value in record.items():
                    if isinstance(value, (int, float)):
                        if pd.isna(value):
                            cleaned_record[key] = ''
                        else:
                            cleaned_record[key] = str(value)
                    else:
                        cleaned_record[key] = str(value) if value is not None else ''
                cleaned_data.append(cleaned_record)
            preview_data = cleaned_data
        
        return jsonify({
            'success': True,
            'columns': columns,
            'preview_data': preview_data,
            'total_rows': len(df),
            'file_size_mb': file_size_mb
        })
    except Exception as e:
        return jsonify({'error': f'Failed to load file preview: {str(e)}'}), 500

@app.route('/api/ai-suggestions/<file_id>')
def ai_suggestions(file_id):
    """
    Generate AI-powered cleaning suggestions for a dataset.

    This endpoint profiles the data, sends the profile to a Google AI model,
    and returns the cleaning suggestions provided by the AI.

    Args:
        file_id (str): The UUID of the file to get suggestions for.

    Returns:
        Response: A JSON response containing the AI-generated cleaning plan.
    """
    try:
        file_path, _ = find_file_by_uuid(file_id)
        if not file_path or not os.path.exists(file_path):
            return jsonify({'error': 'File not found'}), 404

        # Profile the data to get the analysis JSON
        analysis_json = profile_data(file_path)
        
        # Send the analysis to the AI agent
        ai_response_str = send_to_google_ai(analysis_json)
        print(ai_response_str)
        # Clean the response string
        # The model might return a string enclosed in ```json ... ```
        if ai_response_str.strip().startswith('```json'):
            ai_response_str = ai_response_str.strip()[7:-4]

        # Parse the JSON response from the AI
        suggestions = json.loads(ai_response_str)
        
        return jsonify(suggestions)
    except Exception as e:
        return jsonify({'error': f'Failed to get AI suggestions: {str(e)}'}), 500

@app.route('/api/clean-data/<file_id>', methods=['POST'])
def clean_data(file_id):
    """
    Apply a cleaning plan to the data.

    This endpoint takes a cleaning plan as a JSON payload, applies it to the
    specified dataset, and saves the cleaned data to a new file.

    Args:
        file_id (str): The UUID of the original file to clean.

    Returns:
        Response: A JSON response indicating success, the ID of the cleaned file,
                  and a log of the cleaning operations.
    """
    try:
        original_file_path, _ = find_file_by_uuid(file_id)
        if not original_file_path or not os.path.exists(original_file_path):
            return jsonify({'error': 'Original file not found'}), 404

        data = request.get_json()
        cleaning_plan = data.get('cleaning_plan')

        if not cleaning_plan:
            return jsonify({'error': 'No cleaning plan provided'}), 400

        # Load the original dataframe
        df = pd.read_csv(original_file_path)

        # Apply the cleaning plan
        cleaned_df, log = apply_cleaning_plan(df, cleaning_plan)

        # Save the cleaned file
        cleaned_filename = f"cleaned_{file_id}.csv"
        cleaned_file_path = os.path.join(app.config['UPLOAD_FOLDER'], cleaned_filename)
        cleaned_df.to_csv(cleaned_file_path, index=False)

        return jsonify({
            'success': True,
            'message': 'Data cleaned successfully!',
            'cleaned_file_id': cleaned_filename,
            'log': log
        })
    except Exception as e:
        return jsonify({'error': f'An error occurred during cleaning: {str(e)}'}), 500

@app.route('/api/download-cleaned/<file_id>')
def download_cleaned_data(file_id):
    """
    Download the cleaned data file.

    Args:
        file_id (str): The UUID of the original file, used to find the cleaned version.

    Returns:
        Response: The cleaned CSV file as an attachment.
    """
    try:
        # file_id is the UUID of the original file.
        cleaned_filename = f"cleaned_{file_id}.csv"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], cleaned_filename)

        if os.path.exists(file_path):
            _, original_filename = find_file_by_uuid(file_id)
            download_name = f"cleaned_{original_filename}" if original_filename else cleaned_filename
            return send_file(file_path, as_attachment=True, download_name=download_name)
        else:
            return jsonify({'error': 'Cleaned file not found'}), 404
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

@app.route('/api/discover-schema/<file_id>')
def get_schema(file_id):
    """
    Discover the schema of a JSON or XML file and get an AI suggestion for flattening.

    Args:
        file_id (str): The UUID of the semi-structured file.

    Returns:
        Response: A JSON response containing the discovered schema and an AI suggestion
                  for the record path to use for flattening.
    """
    try:
        file_path, _ = find_file_by_uuid(file_id)
        if not file_path or not os.path.exists(file_path):
            return jsonify({'error': 'File not found'}), 404

        schema = discover_schema(file_path)
        ai_suggestion = get_flattening_suggestion(schema)
        
        return jsonify({
            'success': True,
            'schema': schema,
            'ai_suggestion': ai_suggestion
        })
    except Exception as e:
        return jsonify({'error': f'Schema discovery failed: {str(e)}'}), 500

@app.route('/api/flatten-data/<file_id>', methods=['POST'])
def flatten_and_profile(file_id):
    """
    Flatten a semi-structured file and profile the resulting tabular data.

    This endpoint takes a record path, flattens the JSON or XML file into a
    DataFrame, saves it as a new CSV file, and then profiles the new file.

    Args:
        file_id (str): The UUID of the semi-structured file to flatten.

    Returns:
        Response: A JSON response containing the profile of the flattened data
                  and the new file ID.
    """
    try:
        file_path, original_filename = find_file_by_uuid(file_id)
        if not file_path or not os.path.exists(file_path):
            return jsonify({'error': 'File not found'}), 404

        data = request.get_json()
        record_path = data.get('record_path')
        if not record_path:
            return jsonify({'error': 'Record path is required.'}), 400

        # Flatten the data
        df = flatten_data(file_path, record_path)

        # Generate a new UUID for the flattened file
        new_file_uuid = str(uuid.uuid4())
        base_filename = '_'.join(original_filename.split('_')[1:])
        flattened_filename = f"{new_file_uuid}_flattened_{base_filename}.csv"
        if not flattened_filename.endswith('.csv'):
            flattened_filename += '.csv'

        flattened_file_path = os.path.join(app.config['UPLOAD_FOLDER'], flattened_filename)
        df.to_csv(flattened_file_path, index=False)

        # Profile the new tabular data
        profile = profile_data(flattened_file_path)
        profile['file_id'] = new_file_uuid
        profile['info'] = get_file_info(flattened_file_path)
        profile['info']['name'] = f"flattened_{base_filename}"
        
        # The frontend will now use the new UUID for cleaning
        return jsonify({
            'success': True,
            'message': 'Data flattened and profiled successfully!',
            'data': profile,
            'flattened_file_id': new_file_uuid
        })
    except Exception as e:
        return jsonify({'error': f'Data flattening failed: {str(e)}'}), 500
@app.route('/ml-preparation')
def ml_preparation():
    """
    Render the ML Preparation page.

    This page allows users to prepare their cleaned data for machine learning tasks.
    It requires a cleaned version of the file to be present.

    Returns:
        str: The rendered HTML of the ML preparation page or a redirect on error.
    """
    try:
        file_id = session.get('file_id')
        if not file_id:
            flash('No file selected for ML preparation.')
            return redirect(url_for('index'))

        # Check if the cleaned file exists
        cleaned_filename = f"cleaned_{file_id}.csv"
        cleaned_file_path = os.path.join(app.config['UPLOAD_FOLDER'], cleaned_filename)
        
        if not os.path.exists(cleaned_file_path):
            flash('Cleaned file not found. Please clean the data first.')
            return redirect(url_for('data_cleaning'))

        _, original_filename = find_file_by_uuid(file_id)
        original_filename = '_'.join(original_filename.split('_')[1:]) if original_filename else 'data'

        return render_template('ml_preparation.html', file_id=file_id, filename=original_filename)
    except Exception as e:
        flash(f'Error loading ML preparation page: {str(e)}')
        return redirect(url_for('index'))

@app.route('/api/ml/target-suggestions/<file_id>')
def ml_target_suggestions(file_id):
    """
    Get AI-powered suggestions for the ML target column.

    Args:
        file_id (str): The UUID of the original file, used to find the cleaned version.

    Returns:
        Response: A JSON response containing a list of suggested target columns.
    """
    try:
        cleaned_filename = f"cleaned_{file_id}.csv"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], cleaned_filename)

        if not os.path.exists(file_path):
            return jsonify({'error': 'Cleaned file not found'}), 404
        
        suggestions = get_target_suggestions(file_path)
        return jsonify(suggestions)
    except Exception as e:
        return jsonify({'error': f'Failed to get target suggestions: {str(e)}'}), 500

@app.route('/api/ml/preview-plan/<file_id>', methods=['POST'])
def ml_preview_plan(file_id):
    """
    Generate a preview of the ML preparation plan.

    This endpoint takes a target column and generates a plan for preprocessing
    the data for a machine learning model.

    Args:
        file_id (str): The UUID of the original file.

    Returns:
        Response: A JSON response containing the ML preparation plan.
    """
    try:
        data = request.get_json()
        target_column = data.get('target_column')
        if not target_column:
            return jsonify({'error': 'No target column provided'}), 400

        cleaned_filename = f"cleaned_{file_id}.csv"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], cleaned_filename)

        if not os.path.exists(file_path):
            return jsonify({'error': 'Cleaned file not found'}), 404
            
        plan = preview_ml_plan(file_path, target_column)
        return jsonify(plan)
    except Exception as e:
        return jsonify({'error': f'Failed to generate ML plan preview: {str(e)}'}), 500

@app.route('/api/ml/prepare/<file_id>', methods=['POST'])
def ml_prepare_data(file_id):
    """
    Execute the full ML preparation pipeline.

    This endpoint takes a target column, runs the ML preparation pipeline,
    and saves the ML-ready data to a new file.

    Args:
        file_id (str): The UUID of the original file.

    Returns:
        Response: A JSON response containing the results of the ML pipeline execution.
    """
    try:
        data = request.get_json()
        target_column = data.get('target_column')
        if not target_column:
            return jsonify({'error': 'No target column provided'}), 400

        cleaned_filename = f"cleaned_{file_id}.csv"
        cleaned_file_path = os.path.join(app.config['UPLOAD_FOLDER'], cleaned_filename)

        if not os.path.exists(cleaned_file_path):
            return jsonify({'error': 'Cleaned file not found'}), 404

        ml_ready_filename = f"ml_ready_{file_id}.csv"
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], ml_ready_filename)

        results = execute_ml_pipeline(cleaned_file_path, target_column, output_path)
        
        return jsonify(results)
    except Exception as e:
        return jsonify({'success': False, 'error': f'An error occurred during ML preparation: {str(e)}'}), 500

@app.route('/api/ml/download/<file_id>')
def download_ml_ready_data(file_id):
    """
    Download the ML-ready data file.

    Args:
        file_id (str): The UUID of the original file, used to find the ML-ready version.

    Returns:
        Response: The ML-ready CSV file as an attachment.
    """
    try:
        ml_ready_filename = f"ml_ready_{file_id}.csv"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], ml_ready_filename)

        if os.path.exists(file_path):
            _, original_filename = find_file_by_uuid(file_id)
            download_name = f"ml_ready_{original_filename}" if original_filename else ml_ready_filename
            return send_file(file_path, as_attachment=True, download_name=download_name)
        else:
            return jsonify({'error': 'ML-ready file not found'}), 404
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
