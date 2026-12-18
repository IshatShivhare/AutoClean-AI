# Architecture

AutoClean is a Python package (`src/autoclean`) with a thin Flask app on top. Everything the web app does is also available from the command line, because both call the same core modules.

## Data flow

```mermaid
flowchart LR
    A[Upload] --> B[io / semistructured<br>read and flatten]
    B --> C[profiling<br>column profiles]
    C --> D[cleaning.rules<br>suggestions]
    D --> E{AI enabled?}
    E -- yes --> F[llm.cleaning_advisor<br>review + validate]
    E -- no --> G[User review]
    F --> G
    G --> H[cleaning.executor<br>apply plan, record changes]
    H --> I[ml.planner<br>per-column plan]
    I --> J{AI enabled?}
    J -- yes --> K[llm.ml_advisor<br>review + validate]
    J -- no --> L[User review]
    K --> L
    L --> M[ml.pipeline + ml.training<br>split, fit, compare]
    M --> N[reporting + bundle<br>report, script, model]
```

## Modules

| Module | Responsibility |
|---|---|
| `config` | `Settings` read from environment variables and `.env`. |
| `io` | Load CSV/TSV (delimiter and encoding detection), Excel, JSON Lines and Parquet. Save and load Parquet between steps so types survive. |
| `semistructured` | Find repeating records in JSON (JSON Pointer paths) and XML (tag paths), and flatten them. XML is parsed with `defusedxml`. |
| `profiling` | One `ColumnProfile` per column: kind, counts, numeric/date summaries, histograms, top values, inferred types, placeholders, whitespace, label variant groups, outliers. Sampled above 200k rows. |
| `cleaning.ops` | Pure cleaning functions. Each takes a DataFrame and returns a new one; missing values stay missing. Imports only `re`, `numpy` and `pandas`, so the module is copied verbatim into exported scripts. |
| `cleaning.operations` | Registry: label, category, which column kinds each operation applies to, and a pydantic model for its parameters. |
| `cleaning.rules` | Turns a profile into ordered `Suggestion`s, with no AI involved. |
| `cleaning.executor` | Runs a plan in the given order. Missing columns are skipped and failures are reported without stopping later steps. Records values changed, filled, made missing and rows removed, with examples. |
| `cleaning.codegen` | Writes a standalone script that reproduces a plan exactly (a test checks this). |
| `llm.client` | `google-genai` wrapper that asks for JSON matching a pydantic schema; one `LLMError` for every failure; a per-session rate limiter. |
| `llm.cleaning_advisor` | Builds the prompt (sample values only with consent), validates the answer against real columns, values and operations, and merges it with the rules. |
| `ml.analysis` / `ml.planner` | Target suggestions, task detection, mutual-information signal, and a per-feature `MLPlan` (imputer, encoder, scaler, date parts). `validate_plan` repairs user edits. |
| `llm.ml_advisor` | Lets Gemini adjust a plan using only fixed choices; changes that do not fit a feature's kind are rejected. |
| `ml.pipeline` | Builds a `ColumnTransformer` with one small pipeline per feature. Splits before fitting. |
| `ml.training` | Cross-validates each model against a dummy baseline, scores on the test split, computes permutation importance and the confusion matrix. |
| `reporting` | Server-rendered SVG charts and Jinja fragments, used both inside the app and in the standalone report. |
| `bundle` / `runner` | Zip export, and the headless end-to-end run behind `autoclean run`. |
| `web` | Flask app factory, SQLite project store, job runner, JSON API, pages, and static assets. |

## Key decisions

**Rules first, AI second.** Deterministic rules produce every suggestion, so the app is fully usable offline and is testable. Gemini only refines: picking a better method, explaining it, or merging semantic label variants. Its output must match a schema whose operation names are an enum. It is then checked again against the real column names, the actual values (for label mappings) and the column kinds each operation accepts. Anything that does not fit is discarded and counted, and the user is told.

**Decimal marks.** Text numbers are checked for their decimal mark per column. `3,50` and `1.234,50` mean a decimal comma, `2.5` and `1,234.5` a decimal point, and `1,234` is ambiguous and ignored. Columns that mix both styles are flagged and not converted automatically, because either reading would corrupt some values.

**Explicit order.** Suggestions come in a fixed category order: structure, placeholders, whitespace, types, labels, duplicates, missing values, outliers. Each step prepares the next: placeholders become missing before the missing values are filled, and text becomes numbers before outliers are measured. The executor runs steps exactly in the order shown. Label mappings match case-, space- and punctuation-insensitively, so they stay correct whatever ran before them.

**Always from the original upload.** Applying a plan re-runs it on `raw.parquet`, never on the previous result, so applying again is predictable.

**Stages are files.** A project folder holds `raw.parquet`, `profile_raw.json`, `suggestions.json`, `clean.parquet`, `ml_plan.json`, `training.json`, `model.joblib` and so on. The project's state is derived from which files exist. Re-running a stage deletes the files of every later stage, so stale results can never be shown.

**No leakage.** The split happens before any imputer, encoder or scaler is fitted. Target encoding uses scikit-learn's cross-fitted `TargetEncoder`. Every model is compared with a dummy baseline, and a warning appears if nothing beats it.

**One rendering path.** Charts are SVG strings built in Python and styled by CSS classes. The same fragments appear in the app (fetched as HTML) and in the downloadable report (inlined), so the two always match and work under a strict CSP.

## Security model

- **Ownership.** Each browser gets a random owner id in a signed, HttpOnly, SameSite=Lax session cookie. Projects and jobs are visible only to their owner; anything else returns 404. Without `AUTOCLEAN_SECRET_KEY`, the signing key is generated once and stored in the data folder, so restarts keep sessions valid.
- **Routing.** Project and job ids are UUIDs, routed with Flask's `uuid` converter and re-validated before any path is built, so ids cannot traverse directories.
- **CSRF.** Every state-changing `/api/` request must carry `X-Requested-With: AutoClean`. Browsers cannot add that header cross-site without a CORS preflight, which the app does not allow.
- **XSS.** Templates autoescape. Browser code inserts untrusted text with `textContent` only. Server-rendered fragments are the only HTML inserted, and they are escaped at render time.
- **Headers.** `Content-Security-Policy` allows only same-origin scripts, styles and fonts, with no inline code. The downloadable report has its own CSP that allows only its inline CSS and JS. `nosniff`, `Referrer-Policy`, `X-Frame-Options` and `Permissions-Policy` are also set.
- **Uploads.** There is a size limit, an extension allow-list, and the stored filename is fixed (`source.<ext>`). The original name is only displayed. XML is parsed with `defusedxml`, which blocks entity expansion.
- **Retention.** A background thread deletes projects untouched for `AUTOCLEAN_RETENTION_HOURS`.
- **AI.** Calls are rate-limited per session and for the whole server. Cell values (including class labels quoted in plan notes) are sent only with the project's consent.
- **Trusted plan fields.** When training, the server takes the target, task and column kinds from the plan it built itself. Only the editable choices (include, imputer, encoder, scaler, models, test size) come from the browser.
- **Exported scripts.** Column names, file names and parameter values reach `clean_data.py` only through `repr()` in code or a strict filter in comments and the docstring, so a crafted header cannot become code.

## Adding a cleaning operation

1. Write the function in `cleaning/ops.py` as `def my_op(df, column, **params) -> DataFrame`. It must return a new frame and keep missing values missing. Use only `re`, `numpy` and `pandas`.
2. Register it in `cleaning/operations.py` with a label, category, applicable column kinds and a params model.
3. If a rule should propose it, add that in `cleaning/rules.py`. If it has parameters, add an editor for them in `web/static/js/workspace.js` (`renderParams`).
4. Add tests in `tests/test_cleaning_ops.py`. `tests/test_codegen.py` checks that exported scripts still reproduce the executor.

## Scaling notes

Jobs run in an in-process thread pool, and metadata lives in SQLite. That suits a single container serving a team. To scale out, replace `JobRunner` with a queue such as RQ or Celery and move `ProjectStore` to Postgres and object storage. The rest of the code only depends on their interfaces.
