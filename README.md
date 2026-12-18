# AutoClean AI

Find what’s wrong with a spreadsheet, approve every fix, and leave with clean data, a report of every change and a baseline model.

![Reviewing proposed fixes: each card shows the problem, the fix, its settings and the reason](docs/images/clean.png)

AutoClean profiles a table, proposes cleaning steps with a reason for each, and applies only the ones you approve. Every change is recorded: which values changed, which became missing, which rows were removed. It then prepares the data for machine learning with a scikit-learn pipeline you can inspect and edit, compares baseline models fairly, and exports everything, including a Python script that repeats the cleaning on next month’s file.

Gemini is optional. Built-in rules find and fix most problems on their own. With an API key, Gemini also reviews the suggestions and merges labels that mean the same thing (“US” and “United States”). Its answers are checked against the real columns and values before you see them.

## What it does

- **Reads** CSV and TSV (delimiter and encoding detection, decimal commas such as `3,50`), Excel, JSON Lines, Parquet, and nested JSON or XML, where it finds the repeating records for you.
- **Profiles** every column: kind, missing values, distribution, top values and correlations, plus problems such as numbers or dates stored as text, Unix timestamps, placeholders like `N/A` or `-`, stray spaces, labels spelled several ways, duplicates and outliers.
- **Suggests fixes** in a sensible order, each with its reason and alternatives. You can untick a fix, switch its method or edit a label mapping.
- **Applies** the approved steps to the original upload and shows what each step changed, with examples marked up like proofreading corrections.
- **Prepares data for ML**: per-column imputation, encoding (one-hot, ordinal or target), scaling and date features, all fitted on the training split only.
- **Trains baselines**: logistic or ridge regression, random forest and gradient boosting. Each is cross-validated and compared with a model that learns nothing, with test metrics, permutation importance and a confusion matrix.
- **Exports** cleaned data, a self-contained HTML report, the cleaning plan (JSON), a standalone pandas script, the fitted pipeline (`model.joblib`) and model-ready train/test files.

![Model results: comparison with a baseline, feature importance and confusion matrix](docs/images/model.png)

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/IshatShivhare/AutoClean-AI.git
cd AutoClean-AI
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
python -m autoclean serve          # open http://127.0.0.1:8000
```

On the home page, choose **Open the sample customer file** to try it without your own data.

To turn on Gemini, copy `.env.example` to `.env` and set `GOOGLE_API_KEY` (create one in [Google AI Studio](https://aistudio.google.com/)). Check that it works with:

```bash
python -m autoclean check-ai
```

### Docker

```bash
docker compose up --build          # open http://localhost:8000
```

Projects are kept in the `autoclean-data` volume. Settings in `.env` are picked up automatically.

### Command line

```bash
# EDA report for any file
python -m autoclean profile data.csv -o report.html

# Profile, apply the suggested cleaning, train for a target and write a bundle
python -m autoclean run data.csv --target churn -o bundle.zip

# Re-apply a plan exported from the app to a new file
python -m autoclean clean new_data.csv --plan cleaning_plan.json -o cleaned.csv
```

`run` uses the built-in rules plus Gemini when it is configured. Add `--no-ai` to skip Gemini, or `--share-samples` to let it see example values (needed for label merging).

## Configuration

Every setting is an environment variable; a `.env` file in the working directory also works.

| Variable | Default | What it does |
|---|---|---|
| `GOOGLE_API_KEY` | not set | Gemini API key. Without it, AI review is off. |
| `AUTOCLEAN_GEMINI_MODEL` | `gemini-flash-latest` | Any Gemini model that supports JSON output. |
| `AUTOCLEAN_AI_ENABLED` | `true` | Switches AI assistance off even when a key is set. |
| `AUTOCLEAN_AI_CALLS_PER_HOUR` | `30` | Gemini calls allowed per browser session per hour. |
| `AUTOCLEAN_AI_CALLS_PER_HOUR_TOTAL` | `300` | Gemini calls allowed per hour across the whole server. |
| `AUTOCLEAN_SECRET_KEY` | generated once | Signs session cookies. If unset, a key is generated and kept in the data folder. Set it explicitly when running more than one instance. |
| `AUTOCLEAN_COOKIE_SECURE` | `false` | Set to `true` when the app is served over HTTPS. |
| `AUTOCLEAN_TRUST_PROXY` | `false` | Honour `X-Forwarded-*` headers behind a reverse proxy or hosting platform. |
| `AUTOCLEAN_DATA_DIR` | `data` | Where projects and job state are stored. |
| `AUTOCLEAN_MAX_UPLOAD_MB` | `100` | Upload size limit. |
| `AUTOCLEAN_RETENTION_HOURS` | `24` | Projects untouched for this long are deleted. `0` keeps them. |
| `AUTOCLEAN_JOB_WORKERS` | `2` | Threads for profiling, AI calls and training. |
| `AUTOCLEAN_LOG_LEVEL` | `INFO` | Log level for the `autoclean` loggers. |
| `PORT` | `8000` | Port used by `serve` (set automatically by most hosting platforms). |

## Privacy

- Uploads stay on the server that runs AutoClean, are visible only to the browser session that uploaded them, and are deleted after `AUTOCLEAN_RETENTION_HOURS`.
- With AI review on, Gemini receives column names and summary statistics. Example values (up to 30 per text column) are sent only if the project opts in. With AI review off, nothing is sent anywhere.

## How it works

1. **Load** the file into a table (Parquet is used between steps, so column types survive).
2. **Profile** every column and flag problems.
3. **Suggest** fixes with deterministic rules; optionally let Gemini review them. AI output is validated against the real columns, values and operations.
4. **Clean** by running the approved steps in order on the original upload, recording what each step changed.
5. **Model**: split first, then fit the preprocessing and models on the training rows only.
6. **Export** the data, report, plan, script and pipeline.

[docs/architecture.md](docs/architecture.md) covers the modules, the data flow, the security model and how to add a new cleaning operation.

## Development

```bash
pip install -e ".[dev]"
pytest                                       # offline: AI calls are faked
ruff check src tests samples
ruff format --check src tests samples
python samples/make_samples.py               # regenerate the demo datasets
```

CI runs the tests on Python 3.11, 3.12 and 3.13 with the latest pandas, and on Python 3.11 with pandas 2.2, then builds and starts the Docker image.

```text
src/autoclean/
  io.py, semistructured.py   file loading; JSON/XML record discovery and flattening
  profiling.py               column profiles and issue detection
  cleaning/                  operations, rules, executor, script export
  llm/                       Gemini client, cleaning advisor, ML advisor
  ml/                        target suggestions, plans, pipelines, training
  reporting/                 SVG charts, HTML fragments, standalone report
  web/                       Flask app: project store, jobs, API, pages, UI assets
  cli.py, runner.py, bundle.py
tests/                       pytest suite
samples/                     demo datasets and the script that generates them
```

On Windows, if Smart App Control blocks the `autoclean.exe` launcher, use `python -m autoclean` instead; the two are equivalent.

## Ideas for later

- Accounts and shared projects (sessions are anonymous today).
- Reading straight from databases such as Postgres or BigQuery.
- Hyperparameter search and text features for free-text columns.

## License

MIT, see [LICENSE](LICENSE). The bundled Atkinson Hyperlegible fonts are licensed under the SIL Open Font License; see `src/autoclean/web/static/fonts/`.
