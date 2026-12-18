# AutoClean AI: AI-Driven Data Cleaning & ML Preparation Studio

**AutoClean AI is a state-of-the-art, AI-powered web application designed to automate the complex process of data cleaning and machine learning preparation. By leveraging the latest Google Gemini 2.5 Flash models, it transforms raw, messy datasets into clean, analysis-ready data through an interactive, transparent, and intelligent workflow.**

---

## 🚀 The Vision
In modern data science, the majority of time is consumed by data preparation—a process that is often manual, error-prone, and a major bottleneck to achieving reliable insights. 

**AutoClean AI** serves as your **AI Data Engineer**, providing a sophisticated interface where users collaborate with an AI agent to identify data quality issues, apply advanced normalization, and prepare features for machine learning models.

## ✨ Key Features

- **Multi-Format Ingestion:** Seamlessly handles CSV, Excel (XLSX, XLS), TSV, JSON, and XML files.
- **Automated EDA Reports:** Automatically generates comprehensive, interactive HTML profiling reports using `ydata-profiling`, providing deep insights into distributions, correlations, and missing values.
- **Advanced AI Reasoning:** Utilizes **Google Gemini 2.5 Flash** to analyze data profiles and generate intelligent cleaning plans with detailed reasoning for every suggested operation.
- **Intelligent Label Normalization:** Automatically identifies and maps inconsistent categorical values (e.g., standardizing "USA", "U.S.A.", and "US" into "United States").
- **Semi-Structured Data Flattening:** Discovers schemas for complex JSON/XML files and utilizes AI to suggest optimal record paths for flattening into tabular formats.
- **Full ML Preparation Pipeline:**
    - **Target Suggestion:** AI-powered analysis to recommend the most suitable target columns for classification or regression.
    - **Feature Importance:** Calculates Mutual Information scores to identify the most predictive features.
    - **Automated Preprocessing:** Generates and executes plans for encoding (One-Hot, Label), scaling (Standard, MinMax, Robust), and temporal feature engineering.
- **Deterministic Execution:** A robust cleaning engine applies approved plans using stable, reproducible pandas operations.

## 🛠 Technology Stack

- **Backend:** Python 3.9+, Flask, Pandas, NumPy, Scikit-learn
- **AI Engine:** Google Gemini 2.5 Flash API (`google-generativeai`)
- **EDA Engine:** `ydata-profiling` (formerly Pandas Profiling)
- **Frontend:** Modern HTML5, CSS3 (Glassmorphism & Vibrant UI), Vanilla JavaScript
- **Environment:** `python-dotenv` for secure configuration

---

## 📁 Project Structure

```text
AutoClean AI/
├── backend/                # Flask Backend Application
│   ├── app.py              # Main entry point & API routes
│   ├── config.py           # Application configuration
│   ├── requirements.txt    # Python dependencies
│   ├── core/               # Core Data Processing Logic
│   │   ├── agent.py        # Gemini AI Integration (Cleaning & Flattening)
│   │   ├── cleaner.py      # Deterministic cleaning execution engine
│   │   ├── discoverer.py   # XML/JSON schema discovery
│   │   ├── flattener.py    # Semi-structured data flattener
│   │   └── profiler.py     # Data profiling & ydata-profiling integration
│   ├── ml/                 # Machine Learning Preparation Module
│   │   ├── ml_agent.py     # AI for ML preparation plans
│   │   ├── ml_pipeline.py  # ML workflow orchestration
│   │   ├── ml_processing.py# ML-specific data transformations
│   │   └── ml_profiler.py  # Feature importance & ML data analysis
│   └── uploads/            # Secure storage for processed files
└── frontend/               # Modern Web Interface
    ├── static/             # Assets (CSS, JS)
    │   ├── styles.css      # Premium UI styling
    │   ├── script.js       # Core frontend logic
    │   └── ml_preparation.js # ML workflow logic
    └── templates/          # Jinja2 HTML Templates
        ├── index.html      # Landing & Upload Studio
        ├── data_cleaning.html # Interactive Cleaning Workspace
        ├── ml_preparation.html # ML Readiness Lab
        └── about.html      # Project Documentation
```

---

## ⚙️ Setup and Local Installation

### Prerequisites
- Python 3.9+
- Google Gemini API Key (obtained from [Google AI Studio](https://aistudio.google.com/))

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/autoclean-ai.git
cd autoclean-ai
```

### 2. Setup Backend Environment
```bash
# Navigate to backend directory
cd backend

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install core dependencies
pip install -r requirements.txt
```

### 3. Configure API Keys
Create a `.env` file in the `backend/` directory:
```env
GOOGLE_API_KEY="YOUR_GEMINI_API_KEY_HERE"
```

### 4. Launch the Studio
```bash
python app.py
```
*The application will be live at `http://localhost:5000`*

---

## 🔄 The AutoClean AI Workflow

1.  **Ingestion & Discovery:** Upload tabular or semi-structured data. For JSON/XML, the AI suggests the best record path to flatten the data.
2.  **Automated Profiling:** The system generates a comprehensive `eda_report.html` and a structured data quality profile.
3.  **AI Consultation:** Gemini 2.5 Flash analyzes the profile to propose a multi-step cleaning plan, including outlier detection, missing value strategies, and label normalization.
4.  **Interactive Refinement:** Users review, edit, and approve individual cleaning steps in the interactive workspace.
5.  **Clean Execution:** The engine applies the approved operations, logging every change for full auditability.
6.  **ML Readiness Lab:** Select a target variable, view feature importance, and let the AI generate an optimized preprocessing pipeline (scaling, encoding, engineering) to produce model-ready data.

---

## 🔮 Roadmap
- **Custom Transformers:** Allow users to inject custom Python snippets into the cleaning pipeline.
- **Model Training Integration:** One-click baseline model training (AutoML) after data preparation.
- **Database Connectors:** Direct integration with Snowflake, BigQuery, and Postgres.
- **Collaborative Cleaning:** Multi-user support for large-scale data preparation projects.

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.