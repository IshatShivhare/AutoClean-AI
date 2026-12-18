/**
 * @file This script handles all the client-side interactivity for the main file upload page.
 * It includes functionality for drag-and-drop file uploads, progress simulation,
 * displaying file analysis results, and handling user actions like deleting files
 * and starting the cleaning process.
 */

// --- Enhanced Notification System ---

/**
 * Displays a custom notification message on the screen.
 * @param {string} message - The message to be displayed.
 * @param {string} [type='info'] - The type of notification ('success', 'error', 'info', 'warning').
 * @param {number} [duration=4000] - The duration in milliseconds for the notification to be visible.
 */
function showNotification(message, type = 'info', duration = 4000) {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    
    const iconMap = {
        success: 'fas fa-check-circle',
        error: 'fas fa-exclamation-circle',
        info: 'fas fa-info-circle',
        warning: 'fas fa-exclamation-triangle'
    };
    
    notification.innerHTML = `
        <div class="notification-content">
            <i class="${iconMap[type]} notification-icon"></i>
            <div class="notification-message">${message}</div>
            <button class="notification-close" onclick="closeNotification(this)">&times;</button>
        </div>
    `;
    
    document.body.appendChild(notification);
    
    // Animate in
    setTimeout(() => {
        notification.classList.add('show');
    }, 100);
    
    // Auto remove after duration
    setTimeout(() => {
        closeNotification(notification.querySelector('.notification-close'));
    }, duration);
}

/**
 * Closes a notification and removes it from the DOM.
 * @param {HTMLElement} closeBtn - The close button element of the notification.
 */
function closeNotification(closeBtn) {
    const notification = closeBtn.closest('.notification');
    notification.classList.remove('show');
    setTimeout(() => {
        if (notification.parentNode) {
            notification.parentNode.removeChild(notification);
        }
    }, 300);
}

// --- File Upload and Drag & Drop Functionality ---

document.addEventListener('DOMContentLoaded', function() {
    /**
     * Main setup function that runs after the DOM is fully loaded.
     * It initializes all event listeners for file uploads and other UI interactions.
     */
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const progressContainer = document.getElementById('progressContainer');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');
    const filesContainer = document.getElementById('filesContainer');

    // Click to upload
    uploadArea.addEventListener('click', () => {
        fileInput.click();
    });

    // Drag and drop functionality
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            uploadFile(files[0]);
        }
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            uploadFile(e.target.files[0]);
        }
    });

    // Upload file function
    function uploadFile(file) {
        // Validate file size (200MB limit)
        if (file.size > 200 * 1024 * 1024) {
            showNotification('File size exceeds 200MB limit', 'error');
            return;
        }

        // Validate file type
        const allowedTypes = ['csv', 'xlsx', 'xls', 'tsv', 'json', 'xml'];
        const fileExtension = file.name.split('.').pop().toLowerCase();
        
        if (!allowedTypes.includes(fileExtension)) {
            showNotification('File type not supported. Please upload CSV, XLSX, XLS, TSV, JSON, or XML files.', 'error');
            return;
        }

        // Show progress
        showProgress();

        // Create FormData
        const formData = new FormData();
        formData.append('file', file);

        // Upload file
        fetch('/upload', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            hideProgress();
            
            if (data.success) {
                showNotification(data.message, 'success');
                if (data.file_type === 'tabular') {
                    displayFile(data.data);
                } else if (data.file_type === 'semi-structured') {
                    // For now, just log a message. The full UI is a separate step.
                    console.log('Semi-structured file uploaded. Ready for schema discovery.');
                    // You can display basic file info here if desired
                    displaySimpleFile(data.info, data.file_id);
                }
            } else {
                showNotification(data.error || 'Upload failed', 'error');
            }
        })
        .catch(error => {
            hideProgress();
            showNotification('Upload failed: ' + error.message, 'error');
        });
    }

    // Show progress bar
    function showProgress() {
        progressContainer.style.display = 'block';
        progressFill.style.width = '0%';
        progressText.textContent = 'Uploading...';
        
        // Simulate progress
        let progress = 0;
        const interval = setInterval(() => {
            progress += Math.random() * 15;
            if (progress > 90) progress = 90;
            progressFill.style.width = progress + '%';
        }, 200);

        // Store interval ID for cleanup
        progressContainer.intervalId = interval;
    }

    // Hide progress bar
    function hideProgress() {
        if (progressContainer.intervalId) {
            clearInterval(progressContainer.intervalId);
        }
        progressFill.style.width = '100%';
        progressText.textContent = 'Upload Complete!';
        
        setTimeout(() => {
            progressContainer.style.display = 'none';
        }, 1000);
    }

    // Display uploaded file
    function displayFile(fileData) {
        const fileItem = document.createElement('div');
        fileItem.className = 'file-item';
        fileItem.innerHTML = createFileHTML(fileData);
        filesContainer.appendChild(fileItem);
    }

    // Display basic file info for non-tabular files
    function displaySimpleFile(info, fileId) {
        const fileItem = document.createElement('div');
        fileItem.className = 'file-item';
        const sizeMB = (info.size / (1024 * 1024)).toFixed(2);
        fileItem.innerHTML = `
            <div class="file-header">
                <div class="file-name">
                    <i class="fas fa-file"></i> ${info.name}
                </div>
                <div class="file-actions">
                    <button onclick="deleteFile('${fileId}', this)" class="btn btn-danger">
                        <i class="fas fa-trash"></i> Delete
                    </button>
                </div>
            </div>
            <div class="file-info">
                <div class="info-item">
                    <div class="info-label">Size</div>
                    <div class="info-value">${sizeMB} MB</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Extension</div>
                    <div class="info-value">${info.extension}</div>
                </div>
            </div>
             <div class="file-actions-bottom">
                <button class="proceed-btn" onclick="startDiscoveryAndFlattening('${fileId}', this)">
                    <i class="fas fa-sitemap"></i> Discover Schema & Flatten
                </button>
            </div>
        `;
        filesContainer.appendChild(fileItem);
    }

    // Create file HTML
    function createFileHTML(fileData) {
        const info = fileData.info;
        const sizeMB = (info.size / (1024 * 1024)).toFixed(2);
        
        let contentHTML = '';
        
        switch(fileData.type) {
            case 'image':
                contentHTML = `
                    <div class="file-info">
                        <div class="info-item">
                            <div class="info-label">Image Size</div>
                            <div class="info-value">${fileData.image_size[0]} × ${fileData.image_size[1]} pixels</div>
                        </div>
                        <div class="info-item">
                            <div class="info-label">Color Mode</div>
                            <div class="info-value">${fileData.mode}</div>
                        </div>
                    </div>
                `;
                break;
                
            case 'csv':
                contentHTML = `
                    <div class="file-info">
                        <div class="info-item">
                            <div class="info-label">Rows</div>
                            <div class="info-value">${fileData.rows}</div>
                        </div>
                        <div class="info-item">
                            <div class="info-label">Columns</div>
                            <div class="info-value">${fileData.columns.length}</div>
                        </div>
                        <div class="info-item">
                            <div class="info-label">Column Names</div>
                            <div class="info-value">${fileData.columns.join(', ')}</div>
                        </div>
                    </div>
                `;
                break;
                
            case 'json':
                contentHTML = `
                    <div class="file-info">
                        <div class="info-label">JSON Structure</div>
                        <pre style="background: rgba(147, 51, 234, 0.1); padding: 1rem; border-radius: 8px; margin-top: 0.5rem; overflow-x: auto;">${JSON.stringify(fileData.data, null, 2)}</pre>
                    </div>
                `;
                break;
                
            case 'text':
                contentHTML = `
                    <div class="file-info">
                        <div class="info-label">Content Preview</div>
                        <div style="background: rgba(147, 51, 234, 0.1); padding: 1rem; border-radius: 8px; margin-top: 0.5rem; max-height: 200px; overflow-y: auto;">${fileData.content}</div>
                    </div>
                `;
                break;
                
            case 'error':
                contentHTML = `
                    <div class="file-info">
                        <div class="info-label" style="color: #ef4444;">Error</div>
                        <div style="color: #ef4444;">${fileData.error}</div>
                    </div>
                `;
                break;
                
            default:
                contentHTML = '';
        }

        return `
            <div class="file-header">
                <div class="file-name">
                    <i class="fas fa-file"></i> ${info.name}
                </div>
                <div class="file-actions">
                    <button onclick="deleteFile('${fileData.file_id}', this)" class="btn btn-danger">
                        <i class="fas fa-trash"></i> Delete
                    </button>
                </div>
            </div>
            
            <div class="file-info">
                <div class="info-item">
                    <div class="info-label">Size</div>
                    <div class="info-value">${sizeMB} MB</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Extension</div>
                    <div class="info-value">${info.extension}</div>
                </div>
            </div>
            
            <div class="file-actions-bottom">
                <button class="proceed-btn" onclick="selectFileForCleaning('${fileData.file_id}', '${info.name}')">
                    <i class="fas fa-magic"></i> Start AI Data Cleaning
                </button>
            </div>
            
            ${contentHTML}
            
        `;
    }

    // Global variable to store selected file
    let selectedFileForCleaning = null;

    // New function for the semi-structured file workflow
    window.startDiscoveryAndFlattening = function(fileId, button) {
        showNotification('Discovering schema and getting AI suggestion...', 'info');
        button.innerHTML = '<div class="loading"></div> Discovering...';
        button.disabled = true;

        fetch(`/api/discover-schema/${fileId}`)
            .then(response => response.json())
            .then(data => {
                if (!data.success) {
                    showNotification(data.error || 'Schema discovery failed.', 'error');
                    button.innerHTML = '<i class="fas fa-sitemap"></i> Discover Schema & Flatten';
                    button.disabled = false;
                    return;
                }

                const userPath = prompt(
                    'AI suggests the following path for flattening. Confirm or provide a different one:',
                    data.ai_suggestion
                );

                if (!userPath) {
                    showNotification('Flattening cancelled.', 'info');
                    button.innerHTML = '<i class="fas fa-sitemap"></i> Discover Schema & Flatten';
                    button.disabled = false;
                    return;
                }

                showNotification('Flattening data...', 'info');
                button.innerHTML = '<div class="loading"></div> Flattening...';

                return fetch(`/api/flatten-data/${fileId}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ record_path: userPath })
                });
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    showNotification('File flattened successfully! Displaying new tabular data.', 'success');
                    // Remove the old file card and display the new one
                    button.closest('.file-item').remove();
                    displayFile(data.data);
                } else {
                    showNotification(data.error || 'Flattening failed.', 'error');
                    button.innerHTML = '<i class="fas fa-sitemap"></i> Discover Schema & Flatten';
                    button.disabled = false;
                }
            })
            .catch(error => {
                showNotification('An error occurred: ' + error.message, 'error');
                button.innerHTML = '<i class="fas fa-sitemap"></i> Discover Schema & Flatten';
                button.disabled = false;
            });
    };

    // Select file for cleaning function
    window.selectFileForCleaning = function(fileId, fileName) {
        showNotification(`Starting AI data cleaning for "${fileName}"...`, 'info');

        fetch('/start-cleaning', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ file_id: fileId })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                showNotification('Redirecting to AI cleaning interface...', 'success', 2000);
                setTimeout(() => {
                    window.location.href = '/data-cleaning';
                }, 1500);
            } else {
                showNotification(data.error || 'Could not start cleaning session.', 'error');
            }
        })
        .catch(error => {
            showNotification('An error occurred: ' + error.message, 'error');
        });
    };

    // Delete file function
    window.deleteFile = function(fileId, button) {
        if (!confirm('Are you sure you want to delete this file?')) {
            return;
        }

        button.innerHTML = '<div class="loading"></div> Deleting...';
        button.disabled = true;

        fetch(`/delete/${fileId}`, {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                showNotification('File deleted successfully', 'success');
                button.closest('.file-item').remove();
            } else {
                showNotification(data.error || 'Delete failed', 'error');
                button.innerHTML = '<i class="fas fa-trash"></i> Delete';
                button.disabled = false;
            }
        })
        .catch(error => {
            showNotification('Delete failed: ' + error.message, 'error');
            button.innerHTML = '<i class="fas fa-trash"></i> Delete';
            button.disabled = false;
        });
    };

    // Modal functions
    window.showSuccessStories = function() {
        document.getElementById('successModal').style.display = 'block';
    };

    window.showContact = function() {
        document.getElementById('contactModal').style.display = 'block';
    };

    window.closeModal = function(modalId) {
        document.getElementById(modalId).style.display = 'none';
    };

    // Close modal when clicking outside
    window.onclick = function(event) {
        const modals = document.getElementsByClassName('modal');
        for (let modal of modals) {
            if (event.target === modal) {
                modal.style.display = 'none';
            }
        }
    };

    // Contact form submission
    document.querySelector('.contact-form form').addEventListener('submit', function(e) {
        e.preventDefault();
        showNotification('Message sent successfully! We\'ll get back to you soon.', 'success');
        closeModal('contactModal');
        this.reset();
    });
});
