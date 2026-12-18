/**
 * @file This file contains the client-side JavaScript for the ML Preparation page.
 * It handles fetching target column suggestions, generating the ML-ready dataset,
 * and displaying the processing results and logs.
 */

/**
 * Initializes the ML preparation page by setting up event listeners.
 * @param {string} fileId - The unique identifier for the file being processed.
 */
function initializeMLPage(fileId) {
    const targetSelect = document.getElementById('targetColumnSelect');
    const generateBtn = document.getElementById('generateMLBtn');
    const downloadBtn = document.getElementById('downloadMLBtn');

    fetchTargetSuggestions(fileId);

    targetSelect.addEventListener('change', () => {
        generateBtn.disabled = !targetSelect.value;
    });

    generateBtn.addEventListener('click', () => {
        const targetColumn = targetSelect.value;
        if (targetColumn) {
            handleGenerateMLData(fileId, targetColumn);
        }
    });

    downloadBtn.addEventListener('click', () => {
        handleDownloadML(fileId);
    });
}

/**
 * Fetches AI-powered suggestions for the target column from the backend.
 * @param {string} fileId - The file's unique identifier.
 */
function fetchTargetSuggestions(fileId) {
    const loader = document.getElementById('target-loader');
    const content = document.getElementById('target-selection-content');

    fetch(`/api/ml/target-suggestions/${fileId}`)
        .then(response => response.json())
        .then(data => {
            loader.style.display = 'none';
            content.style.display = 'block';
            if (data.success) {
                populateTargetDropdown(data.suggestions);
            } else {
                showNotification(data.error || 'Failed to load target suggestions.', 'error');
            }
        })
        .catch(error => {
            loader.style.display = 'none';
            showNotification('Error fetching target suggestions: ' + error.message, 'error');
        });
}

/**
 * Populates the target column dropdown with suggestions from the backend.
 * @param {Array<object>} suggestions - A list of suggested target columns.
 */
function populateTargetDropdown(suggestions) {
    const select = document.getElementById('targetColumnSelect');
    const description = document.getElementById('target-description');

    suggestions.forEach(suggestion => {
        const option = document.createElement('option');
        option.value = suggestion.column;
        option.textContent = `${suggestion.column} (${suggestion.task_type})`;
        option.dataset.reason = suggestion.reason;
        select.appendChild(option);
    });

    select.addEventListener('change', () => {
        const selectedOption = select.options[select.selectedIndex];
        if (selectedOption.dataset.reason) {
            description.textContent = selectedOption.dataset.reason;
        } else {
            description.textContent = '';
        }
    });
}

/**
 * Handles the process of generating the ML-ready data.
 * It sends a request to the backend and displays the results.
 * @param {string} fileId - The file's unique identifier.
 * @param {string} targetColumn - The selected target column.
 */
function handleGenerateMLData(fileId, targetColumn) {
    const resultsContainer = document.getElementById('results-container');
    const processingLoader = document.getElementById('processing-loader');
    const resultsContent = document.getElementById('results-content');
    const generateBtn = document.getElementById('generateMLBtn');

    resultsContainer.style.display = 'block';
    processingLoader.style.display = 'flex';
    resultsContent.style.display = 'none';
    generateBtn.disabled = true;
    generateBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';

    fetch(`/api/ml/prepare/${fileId}`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ target_column: targetColumn })
    })
    .then(response => response.json())
    .then(data => {
        processingLoader.style.display = 'none';
        if (data.success) {
            resultsContent.style.display = 'block';
            showResults(data);
        } else {
            showNotification(data.error || 'ML preparation failed.', 'error');
            resultsContainer.style.display = 'none';
        }
    })
    .catch(error => {
        processingLoader.style.display = 'none';
        resultsContainer.style.display = 'none';
        showNotification('An error occurred: ' + error.message, 'error');
    })
    .finally(() => {
        generateBtn.disabled = false;
        generateBtn.innerHTML = '<i class="fas fa-cogs"></i> Generate ML-Ready Data';
    });
}

/**
 * Formats the details of a processing log entry into HTML for display.
 * @param {object} log - A single log entry from the processing results.
 * @returns {string} An HTML string representing the formatted log details.
 */
function formatLogDetails(log) {
    const details = log.details;
    let content = '';

    switch (log.action) {
        case 'DROP_COLUMNS':
            content = `
                <p><strong>Columns Dropped:</strong> ${details.columns.join(', ')}</p>
                <p><strong>Remaining Columns:</strong> ${details.remaining_columns}</p>
            `;
            break;

        case 'HANDLE_MISSING':
            content = `
                <p><strong>Column:</strong> ${details.column}</p>
                <p><strong>Strategy:</strong> ${details.strategy}</p>
                <p><strong>Missing Values Filled:</strong> ${details.missing_before}</p>
                <p><strong>Fill Value:</strong> ${details.fill_value}</p>
            `;
            break;

        case 'FEATURE_ENGINEERING':
            content = `
                <p><strong>Original Column:</strong> ${details.column}</p>
                <p><strong>Action:</strong> Datetime Feature Extraction</p>
                <p><strong>New Features:</strong> ${details.features_extracted.join(', ')}</p>
            `;
            break;

        case 'ENCODE_CATEGORICAL':
            let mappingInfo = '';
            if (details.method === 'label_encoding' && details.sample_mapping) {
                const mapping = Object.entries(details.sample_mapping)
                    .map(([key, value]) => `<li>'${key}' → ${value}</li>`)
                    .join('');
                mappingInfo = `<p><strong>Sample Mapping:</strong></p><ul>${mapping}</ul>`;
            } else if (details.method === 'one_hot_encoding') {
                mappingInfo = `<p>Created <strong>${details.new_columns}</strong> new columns for ${details.unique_values} unique values.</p>`;
            } else if (details.method === 'binary_encoding' && details.mapping) {
                 const mapping = Object.entries(details.mapping)
                    .map(([key, value]) => `<li>'${key}' → ${value}</li>`)
                    .join('');
                mappingInfo = `<p><strong>Mapping:</strong></p><ul>${mapping}</ul>`;
            }

            content = `
                <p><strong>Column:</strong> ${details.column}</p>
                <p><strong>Method:</strong> ${details.method.replace(/_/g, ' ')}</p>
                ${mappingInfo}
            `;
            break;

        case 'SCALE_NUMERIC':
            content = `
                <p><strong>Method:</strong> ${details.method}</p>
                <p><strong>Columns Scaled (${details.count}):</strong></p>
                <ul class="column-list">
                    ${details.columns.map(c => `<li>${c}</li>`).join('')}
                </ul>
            `;
            break;
        
        case 'ERROR':
             content = `
                <p class="text-danger"><strong>Error in step ${details.step}:</strong></p>
                <p class="text-danger">${details.error}</p>
            `;
            break;

        default:
            content = `<pre>${JSON.stringify(details, null, 2)}</pre>`;
    }

    return `<div>${content}</div>`;
}

/**
 * Displays the results of the ML preparation process on the page.
 * @param {object} response - The response object from the backend, containing
 *                            metadata and the processing log.
 */
function showResults(response) {
    const { metadata, processing_log } = response;

    // Display metadata
    document.getElementById('data-shape-info').textContent = `Original: (${metadata.original_shape.join(', ')}) → Final: (${metadata.final_shape.join(', ')})`;
    document.getElementById('recommended-algorithms').textContent = metadata.recommended_algorithms.join(', ');

    // Display processing log
    const logAccordion = document.getElementById('log-accordion');
    logAccordion.innerHTML = '';
    processing_log.forEach((log, index) => {
        const logItem = document.createElement('div');
        logItem.className = 'accordion-item';
        
        // Generate a more descriptive title
        let title = log.action.replace(/_/g, ' ');
        if (log.details.column) {
            title = `${title}: <strong>${log.details.column}</strong>`;
        } else if (log.details.columns) {
            const count = log.details.columns.length;
            title = `${title} (${count} column${count > 1 ? 's' : ''})`;
        }

        logItem.innerHTML = `
            <h2 class="accordion-header" id="heading-${index}">
                <button class="accordion-button collapsed" type="button" data-bs-toggle="collapse" data-bs-target="#collapse-${index}" aria-expanded="false" aria-controls="collapse-${index}">
                    ${title}
                </button>
            </h2>
            <div id="collapse-${index}" class="accordion-collapse collapse" aria-labelledby="heading-${index}" data-bs-parent="#log-accordion">
                <div class="accordion-body">
                    ${formatLogDetails(log)}
                </div>
            </div>
        `;
        logAccordion.appendChild(logItem);
    });

    // Enable download button
    const downloadBtn = document.getElementById('downloadMLBtn');
    downloadBtn.style.display = 'flex';
}

/**
 * Initiates the download of the ML-ready data file.
 * @param {string} fileId - The file's unique identifier.
 */
function handleDownloadML(fileId) {
    window.open(`/api/ml/download/${fileId}`, '_blank');
}

/**
 * Displays a simple notification message on the screen.
 * @param {string} message - The message to display.
 * @param {string} type - The type of notification ('success', 'error', 'info').
 */
function showNotification(message, type) {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    document.body.appendChild(notification);

    setTimeout(() => {
        notification.classList.add('show');
    }, 10);

    setTimeout(() => {
        notification.classList.remove('show');
        setTimeout(() => {
            document.body.removeChild(notification);
        }, 500);
    }, 3000);
}
