# Changelog

## 2.0.0 (2026-12-18)

A rewrite of the original prototype into an installable, tested application.

### Added

- `autoclean` Python package with a command-line interface: `serve`, `profile`, `run`, `clean` and `check-ai`.
- Loading for TSV, JSON Lines and Parquet, delimiter and encoding detection for CSV, and automatic record discovery for nested JSON and XML.
- A built-in profiler that replaces ydata-profiling. It detects numbers or dates stored as text, Unix timestamps, placeholder values, stray whitespace, label variants, duplicates and outliers.
- Rule-based cleaning suggestions that work without AI, with reasons and alternative methods.
- Step-by-step results: values changed, filled, made missing and rows removed, with before/after examples.
- Export of the approved plan as JSON and as a standalone pandas script that reproduces the result exactly.
- An EDA view in the app and a self-contained HTML report covering before and after cleaning, every change and model results.
- ML preparation on scikit-learn pipelines: an editable per-column plan, the split done before fitting, target encoding for many categories, and date features.
- Baseline model comparison with cross-validation, a dummy baseline, test metrics, permutation importance and a confusion matrix. The fitted pipeline and model-ready train/test files can be downloaded.
- A new web interface with a guided workspace (Explore, Clean, Model, Export), background jobs with progress, light and dark themes, and a mobile layout.
- Docker image and compose file, GitHub Actions CI, and documentation.

### Changed

- Gemini is called through `google-genai` with JSON schemas instead of the end-of-life `google-generativeai` SDK. Its output is validated before use, and sample values are only shared when the project opts in.
- Uploads belong to the browser session that created them and are deleted after a configurable retention period.

### Fixed

- Text cleaning turned missing values into the strings `"None"` and `"nan"`, so later fill steps did nothing.
- Cleaning steps were re-sorted so case changes ran before label mapping, and mappings stopped matching.
- Responses from Gemini wrapped in a code fence without a trailing newline failed to parse.
- Missing-value imputation in ML preparation silently did nothing on pandas 3 (copy-on-write).
- Dates were label-encoded as arbitrary integers because cleaned data was stored as CSV.
- File ids from the URL were not validated; on Windows a crafted id could escape the upload folder.
- Excel and TSV uploads failed on the cleaning page; JSON and XML could not be chosen in the file picker.
- The EDA report was written to a single shared file and never shown to users.
- The ML plan used method names the processor did not recognise, so some columns were left unencoded.
- The app ran with the debugger exposed, a hard-coded secret key, and unescaped HTML from uploaded data.
