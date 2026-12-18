import { api, ApiError, fetchFragment, fmt, h, renderSheet, toast, waitForJob } from "./core.js";

const root = document.querySelector("[data-project-id]");
const projectId = root.dataset.projectId;
const $ = (selector) => root.querySelector(selector);
const $$ = (selector) => [...root.querySelectorAll(selector)];

const STEPS = ["explore", "clean", "model", "export"];
let state = null;
let catalog = null;
let currentStep = null;
let suggestions = [];
let mlPlan = null;
const loaded = new Set();

// ------------------------------------------------------------------ chrome

function showError(message) {
  const box = $("[data-error]");
  box.textContent = message || "";
  box.hidden = !message;
}

function setBusy(busy) {
  $$("button[data-apply], button[data-build-plan], button[data-train], button[data-regenerate]")
    .forEach((button) => { button.disabled = busy || button.dataset.locked === "true"; });
}

function renderJob(job) {
  const box = $("[data-job]");
  const active = job && (job.status === "queued" || job.status === "running");
  box.hidden = !active;
  if (active) {
    $("[data-job-fill]").style.width = `${Math.max(4, Math.round(job.progress * 100))}%`;
    $("[data-job-message]").textContent = job.message || "Working…";
  }
}

async function follow(job, successMessage) {
  setBusy(true);
  showError("");
  try {
    await waitForJob(job, renderJob);
    if (successMessage) toast(successMessage, "success");
    return true;
  } catch (error) {
    showError(error.message);
    return false;
  } finally {
    renderJob(null);
    setBusy(false);
    await refresh();
  }
}

async function run(path, body, successMessage) {
  try {
    const { job } = await api(path, { method: "POST", json: body });
    return await follow(job, successMessage);
  } catch (error) {
    showError(error.message);
    return false;
  }
}

function available(step) {
  const s = state.stages;
  if (step === "explore") return s.raw;
  if (step === "clean") return s.raw;
  if (step === "model") return s.clean;
  if (step === "export") return s.raw;
  return false;
}

function renderChrome() {
  const summary = state.clean_summary || state.raw_summary;
  const parts = [];
  if (summary) parts.push(`${fmt.int(summary.rows)} rows`, `${summary.columns} columns`);
  parts.push(state.ai_enabled && state.ai_available ? "AI review on" : "Rule-based suggestions");
  $("[data-meta]").textContent = parts.join(", ");
  $("[data-report-link]").hidden = !state.stages.raw;
  for (const button of $$("[data-step]")) {
    const ok = available(button.dataset.step);
    button.disabled = !ok;
    button.classList.toggle("is-done", isDone(button.dataset.step));
  }
}

function isDone(step) {
  const s = state.stages;
  return { explore: s.raw, clean: s.clean, model: s.training, export: false }[step];
}

async function refresh() {
  state = (await api(`/api/projects/${projectId}`)).project;
  renderChrome();
  return state;
}

async function showStep(step) {
  if (!state.stages.raw) {
    if (state.record_paths) return showRecords();
    return;
  }
  if (!available(step)) step = state.stages.clean ? step : "explore";
  currentStep = step;
  $$("[data-panel]").forEach((panel) => { panel.hidden = panel.dataset.panel !== step; });
  $$("[data-step]").forEach((button) => {
    if (button.dataset.step === step) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  if (location.hash !== `#${step}`) history.replaceState(null, "", `#${step}`);
  try {
    await { explore: loadExplore, clean: loadClean, model: loadModel, export: loadExport }[step]();
  } catch (error) {
    showError(error.message);
  }
}

async function loadFragment(name, force = false) {
  const target = $(`[data-fragment="${name}"]`);
  if (!target || (loaded.has(name) && !force)) return;
  target.innerHTML = await fetchFragment(`/p/${projectId}/fragments/${name}`); // server-rendered, escaped
  window.AutoCleanViz?.enhance(target);
  loaded.add(name);
}

async function loadPreview(stage) {
  const target = $(`[data-preview="${stage}"]`);
  const data = await api(`/api/projects/${projectId}/preview?stage=${stage}&limit=50`);
  renderSheet(target, data);
}

// ------------------------------------------------------------------ records

function showRecords() {
  $$("[data-panel]").forEach((panel) => { panel.hidden = panel.dataset.panel !== "records"; });
  const options = $("[data-record-options]");
  options.replaceChildren(...state.record_paths.map((candidate) => h("button", {
    type: "button",
    class: "record-option",
    onclick: () => run(`/api/projects/${projectId}/records`, { record_path: candidate.path }, "Records loaded.").then(start),
  },
  h("strong", {}, candidate.label),
  h("span", {}, `${fmt.int(candidate.records)} records, ${candidate.fields} fields`),
  h("span", { class: "hint" }, candidate.sample_fields.slice(0, 6).join(", ")))));
}

// ------------------------------------------------------------------ explore

async function loadExplore() {
  if (!loaded.has("preview-raw")) {
    await loadPreview("raw");
    loaded.add("preview-raw");
  }
  await loadFragment("eda-raw");
}

// -------------------------------------------------------------------- clean

const NUMBER_PARAMS = {
  cap_outliers_iqr: ["factor", "Range multiplier (IQR × …)", 0.5, 10, 0.1],
  remove_outliers_iqr: ["factor", "Range multiplier (IQR × …)", 0.5, 10, 0.1],
  remove_outliers_zscore: ["threshold", "Standard deviations", 1, 10, 0.5],
};

function opLabel(name) {
  return catalog.operations[name]?.label || name;
}

function paramsFor(suggestion, operation) {
  if (operation === suggestion.operation) return suggestion.params || {};
  return (suggestion.alt_params || {})[operation] || {};
}

function mappingEditor(pairs) {
  const rows = h("tbody", {});
  const addRow = (from = "", to = "") => {
    const row = h("tr", {},
      h("td", {}, h("input", { type: "text", value: from, "aria-label": "Value to replace", class: "map-from" })),
      h("td", { class: "map-arrow", "aria-hidden": "true" }, "→"),
      h("td", {}, h("input", { type: "text", value: to, "aria-label": "Replace with", class: "map-to" })),
      h("td", {}, h("button", { type: "button", class: "link-button danger", onclick: () => row.remove() }, "Remove")));
    rows.append(row);
  };
  pairs.forEach((pair) => addRow(pair.from ?? pair.source, pair.to ?? pair.target));
  return h("div", { class: "mapping" },
    h("table", { class: "map-table" },
      h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Replace"), h("th", {}), h("th", { scope: "col" }, "With"), h("th", {}))),
      rows),
    h("button", { type: "button", class: "link-button", onclick: () => addRow() }, "Add a mapping"),
    h("p", { class: "hint" }, "Matching ignores case, spaces and punctuation, so “usa” also matches “U.S.A.”."));
}

function renderParams(container, suggestion, operation) {
  const params = paramsFor(suggestion, operation);
  const fields = [];
  if (operation === "map_values") {
    fields.push(mappingEditor(params.mapping || []));
  } else if (operation === "change_case") {
    const select = h("select", { "data-param": "case" },
      ["lower", "upper", "title", "sentence"].map((c) => h("option", { value: c, selected: (params.case || "title") === c }, c[0].toUpperCase() + c.slice(1))));
    fields.push(h("label", { class: "field" }, "Case", select));
  } else if (operation === "fill_constant") {
    fields.push(h("label", { class: "field" }, "Fill with",
      h("input", { type: "text", "data-param": "value", value: params.value ?? "", required: true })));
  } else if (NUMBER_PARAMS[operation]) {
    const [key, label, min, max, step] = NUMBER_PARAMS[operation];
    fields.push(h("label", { class: "field" }, label,
      h("input", { type: "number", "data-param": key, min, max, step, value: params[key] ?? (key === "factor" ? 1.5 : 3) })));
  } else if (operation === "to_datetime" && !params.unit) {
    fields.push(h("label", { class: "check" },
      h("input", { type: "checkbox", "data-param": "dayfirst", checked: Boolean(params.dayfirst) }),
      h("span", {}, "Dates are written day first (31/12/2024)")));
  } else if (operation === "replace_placeholders") {
    fields.push(h("label", { class: "field" }, "Treat these as missing (comma separated)",
      h("input", { type: "text", "data-param": "tokens", value: (params.tokens || []).join(", ") })));
  } else if (operation === "to_numeric" || operation === "to_integer") {
    const select = h("select", { "data-param": "decimal" },
      h("option", { value: ".", selected: params.decimal !== "," }, "Point: 1,234.50"),
      h("option", { value: ",", selected: params.decimal === "," }, "Comma: 1.234,50"));
    fields.push(h("label", { class: "field" }, "Decimal mark", select));
  }
  container.replaceChildren(...fields);
  // Keep settings that have no editor (for example a timestamp unit) so applying never drops them.
  const edited = new Set([...container.querySelectorAll("[data-param]")].map((el) => el.dataset.param));
  const hidden = Object.fromEntries(Object.entries(params).filter(([key]) => !edited.has(key)));
  container.dataset.hidden = operation === "map_values" ? "" : JSON.stringify(hidden);
}

function readParams(card) {
  const operation = card.querySelector("[data-operation]").value;
  const box = card.querySelector("[data-params]");
  const params = box.dataset.hidden ? JSON.parse(box.dataset.hidden) : {};
  if (operation === "map_values") {
    const mapping = [...box.querySelectorAll("tbody tr")]
      .map((row) => ({ from: row.querySelector(".map-from").value, to: row.querySelector(".map-to").value }))
      .filter((pair) => pair.from.trim() !== "" && pair.from !== pair.to);
    return { mapping, match: "normalized" };
  }
  for (const input of box.querySelectorAll("[data-param]")) {
    const key = input.dataset.param;
    if (input.type === "checkbox") params[key] = input.checked;
    else if (input.type === "number") params[key] = Number(input.value);
    else if (key === "tokens") params[key] = input.value.split(",").map((t) => t.trim()).filter(Boolean);
    else params[key] = input.value;
  }
  return params;
}

function appliedStepFor(suggestion, plan) {
  if (!plan) return null;
  const options = [suggestion.operation, ...suggestion.alternatives];
  return plan.steps.find((step) => step.column === suggestion.column && options.includes(step.operation)) || null;
}

function fixCard(suggestion, index, plan) {
  const applied = appliedStepFor(suggestion, plan);
  const checked = plan ? Boolean(applied) : suggestion.category !== "outliers";
  const operation = applied ? applied.operation : suggestion.operation;
  const effective = applied ? { ...suggestion, operation, params: applied.params } : suggestion;
  const checkbox = h("input", { type: "checkbox", id: `fix-${index}`, checked, "data-include": "", onchange: updateCount });
  const select = h("select", { "data-operation": "", id: `fix-op-${index}` },
    [suggestion.operation, ...suggestion.alternatives].map((name) => h("option", { value: name, selected: name === operation }, opLabel(name))));
  const paramsBox = h("div", { class: "fix-params", "data-params": "" });
  renderParams(paramsBox, effective, operation);
  select.addEventListener("change", () => renderParams(paramsBox, suggestion, select.value));

  const card = h("article", { class: `fix fix-${suggestion.severity}`, dataset: { index: String(index) } },
    h("div", { class: "fix-head" },
      checkbox,
      h("label", { for: `fix-${index}`, class: "fix-title" },
        h("span", { class: suggestion.column ? "fix-column" : "fix-column is-table" }, suggestion.column ?? "Whole table"),
        h("span", { class: "fix-issue" }, suggestion.issue),
        suggestion.severity === "high" ? h("span", { class: "visually-hidden" }, " (important)") : null)),
    h("div", { class: "fix-body" },
      h("div", { class: "fix-method" }, h("label", { for: `fix-op-${index}` }, "Fix"), select),
      paramsBox,
      suggestion.reasoning ? h("p", { class: "fix-why" }, suggestion.reasoning) : null,
      h("p", { class: "fix-source" }, suggestion.source === "ai" ? "Suggested by Gemini, checked against your data" : "Found by the built-in checks")));
  return card;
}

function updateCount() {
  const total = $$(".fix [data-include]").length;
  const selected = $$(".fix [data-include]:checked").length;
  $("[data-selected-count]").textContent = `${selected} of ${total} step${total === 1 ? "" : "s"} selected`;
  const apply = $("[data-apply]");
  apply.dataset.locked = selected === 0 ? "true" : "false";
  apply.disabled = selected === 0;
  apply.textContent = selected ? `Apply ${selected} step${selected === 1 ? "" : "s"}` : "Apply selected steps";
}

function renderAdvice(data) {
  const box = $("[data-advice]");
  const items = [];
  if (data.summary) items.push(h("p", { class: "advice-summary" }, h("strong", {}, "Gemini’s read: "), data.summary));
  for (const note of data.notes || []) items.push(h("p", { class: "advice-note" }, note));
  if (!data.used_ai && !(data.notes || []).length) {
    items.push(h("p", { class: "advice-note" }, state.ai_available
      ? "AI review is off for this project; these suggestions come from the built-in checks."
      : "These suggestions come from the built-in checks (no Gemini key is configured on this server)."));
  }
  box.replaceChildren(...items);
}

function renderFixes(data) {
  suggestions = data.suggestions;
  renderAdvice(data);
  const container = $("[data-fixes]");
  if (!suggestions.length) {
    container.replaceChildren(h("div", { class: "empty-state" },
      h("p", {}, h("strong", {}, "No problems found."), " The data already looks consistent. You can apply an empty plan to continue to modelling.")));
    $("[data-apply]").dataset.locked = "false";
    $("[data-apply]").disabled = false;
    $("[data-apply]").textContent = "Continue without changes";
    $("[data-selected-count]").textContent = "Nothing to fix";
    return;
  }
  const groups = [];
  for (const category of catalog.categories) {
    const members = suggestions.map((s, i) => [s, i]).filter(([s]) => s.category === category.key);
    if (!members.length) continue;
    groups.push(h("section", { class: "fix-group", "aria-label": category.label },
      h("h3", { class: "fix-group-title" }, category.label, h("span", { class: "count" }, ` ${members.length}`)),
      members.map(([s, i]) => fixCard(s, i, data.applied_plan))));
  }
  container.replaceChildren(...groups);
  updateCount();
}

function collectSteps() {
  return $$(".fix").filter((card) => card.querySelector("[data-include]").checked).map((card) => {
    const suggestion = suggestions[Number(card.dataset.index)];
    return { operation: card.querySelector("[data-operation]").value, column: suggestion.column, params: readParams(card) };
  });
}

async function loadClean(force = false) {
  if (!state.stages.suggestions) {
    const ok = await run(`/api/projects/${projectId}/suggestions`, undefined, null);
    if (!ok) return;
  }
  if (force || !loaded.has("fixes")) {
    renderFixes(await api(`/api/projects/${projectId}/suggestions`));
    loaded.add("fixes");
  }
  await showCleanResult();
}

async function showCleanResult(force = false) {
  const box = $("[data-clean-result]");
  box.hidden = !state.stages.clean;
  if (!state.stages.clean) return;
  await loadFragment("cleaning", force);
  await loadPreview("clean");
}

async function applyFixes() {
  const steps = collectSteps();
  const invalid = steps.find((s) => s.operation === "fill_constant" && !String(s.params.value ?? "").trim());
  if (invalid) {
    showError(`Enter a value to fill '${invalid.column}' with, or choose another method.`);
    return;
  }
  if ((state.stages.ml_plan || state.stages.training)
      && !window.confirm("Applying again replaces the cleaned data and clears the model plan and results. Continue?")) return;
  const ok = await run(`/api/projects/${projectId}/clean`, { steps }, "Cleaning applied.");
  if (!ok) return;
  ["cleaning", "eda-clean"].forEach((name) => loaded.delete(name));
  resetModelUI();
  await showCleanResult(true);
  const details = $("[data-clean-profile]");
  if (details.open) await loadFragment("eda-clean", true);
  $("[data-clean-result]").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

/** The cleaned data changed: forget the old targets, plan and results. */
function resetModelUI() {
  mlPlan = null;
  loaded.delete("targets");
  loaded.delete("training");
  $("[data-target]").replaceChildren();
  $("[data-target-reason]").textContent = "";
  $("[data-ml-plan]").hidden = true;
  $("[data-plan-rows]").replaceChildren();
  $("[data-ml-notes]").replaceChildren();
  $("[data-model-checks]").replaceChildren();
  $("[data-training]").hidden = true;
  $('[data-fragment="training"]').replaceChildren();
}

// -------------------------------------------------------------------- model

const SELECTS = {
  imputer: { numeric: ["mean", "median", "most_frequent", "constant", "none"], other: ["most_frequent", "constant", "none"] },
  encoder: ["onehot", "ordinal", "target"],
  scaler: ["standard", "robust", "minmax", "none"],
};
const NICE = {
  mean: "Mean", median: "Median", most_frequent: "Most common", constant: "Fixed value", none: "None",
  onehot: "One column per category", ordinal: "Number per category", target: "Target encoding",
  standard: "Standard", robust: "Robust (outlier-safe)", minmax: "0 to 1",
};
const USABLE = ["numeric", "categorical", "datetime", "boolean"];

function selectFor(feature, key, options) {
  return h("select", { "data-field": key, "aria-label": `${key} for ${feature.name}` },
    options.map((value) => h("option", { value, selected: feature[key] === value }, NICE[value] || value)));
}

function renderPlan(plan) {
  mlPlan = plan;
  $("[data-ml-plan]").hidden = false;
  const notes = [];
  if (plan.summary) notes.push(h("p", { class: "advice-summary" }, h("strong", {}, "Gemini’s read: "), plan.summary));
  for (const note of plan.notes) notes.push(h("p", { class: "advice-note" }, note));
  $("[data-ml-notes]").replaceChildren(...notes);

  $("[data-plan-rows]").replaceChildren(...plan.features.map((f, i) => {
    const usable = USABLE.includes(f.kind);
    const include = h("input", { type: "checkbox", "data-field": "include", checked: f.include, disabled: !usable, "aria-label": `Use ${f.name}` });
    const signal = f.importance === null || f.importance === undefined ? "—"
      : h("span", { class: "signal", title: `Relative signal ${f.importance.toFixed(2)}` },
        h("span", { class: "signal-track" }, h("span", { class: "signal-fill", "data-width": String(f.importance) })),
        h("span", { class: "visually-hidden" }, f.importance.toFixed(2)));
    let imputer = "";
    if (f.kind === "datetime") imputer = "Median of each part";
    else if (usable) imputer = selectFor(f, "imputer", f.kind === "numeric" ? SELECTS.imputer.numeric : SELECTS.imputer.other);
    const encoder = ["categorical", "boolean"].includes(f.kind) ? selectFor(f, "encoder", SELECTS.encoder) : (f.kind === "datetime" ? "Date parts" : "");
    const scaler = ["numeric", "datetime"].includes(f.kind) ? selectFor(f, "scaler", SELECTS.scaler) : "";
    return h("tr", { dataset: { index: String(i) } },
      h("th", { scope: "row" }, f.name, " ", h("span", { class: "kind" }, f.kind)),
      h("td", {}, include), h("td", {}, signal), h("td", {}, imputer), h("td", {}, encoder), h("td", {}, scaler),
      h("td", { class: "ac-muted" }, f.reason));
  }));
  $$(".signal-fill").forEach((bar) => { bar.style.width = `${Math.round(Number(bar.dataset.width) * 100)}%`; });

  const models = Object.entries(catalog.models).filter(([, m]) => m.tasks.includes(plan.task));
  $("[data-model-checks]").replaceChildren(...models.map(([key, model]) => h("label", { class: "check" },
    h("input", { type: "checkbox", value: key, checked: plan.models.includes(key), disabled: key === "dummy" }),
    h("span", {}, model.name))));
  $("[data-test-size]").value = String(plan.test_size);
}

function collectPlan() {
  const plan = structuredClone(mlPlan);
  for (const row of $$("[data-plan-rows] tr")) {
    const feature = plan.features[Number(row.dataset.index)];
    for (const input of row.querySelectorAll("[data-field]")) {
      feature[input.dataset.field] = input.type === "checkbox" ? input.checked : input.value;
    }
  }
  plan.models = ["dummy", ...$$("[data-model-checks] input:checked").map((i) => i.value).filter((k) => k !== "dummy")];
  plan.test_size = Number($("[data-test-size]").value);
  return plan;
}

async function loadModel() {
  const select = $("[data-target]");
  if (!loaded.has("targets")) {
    const { targets } = await api(`/api/projects/${projectId}/targets`);
    const names = state.clean_summary.column_names;
    const suggested = new Map(targets.map((t) => [t.column, t]));
    select.replaceChildren(
      h("optgroup", { label: "Suggested" }, targets.map((t) => h("option", { value: t.column }, `${t.column} (${t.task})`))),
      h("optgroup", { label: "Other columns" }, names.filter((n) => !suggested.has(n)).map((n) => h("option", { value: n }, n))));
    const describe = () => {
      const t = suggested.get(select.value);
      $("[data-target-reason]").textContent = t ? t.reason : "Not a typical target; AutoClean will still try.";
    };
    select.onchange = describe; // replaced, not stacked, when targets reload
    loaded.add("targets");
    if (state.stages.ml_plan) {
      const { plan } = await api(`/api/projects/${projectId}/ml/plan`);
      select.value = plan.target;
      renderPlan(plan);
    }
    describe();
  }
  $("[data-training]").hidden = !state.stages.training;
  if (state.stages.training) await loadFragment("training");
}

async function buildPlan() {
  const target = $("[data-target]").value;
  if (!target) return;
  const ok = await run(`/api/projects/${projectId}/ml/plan`, { target }, null);
  if (!ok) return;
  const { plan } = await api(`/api/projects/${projectId}/ml/plan`);
  renderPlan(plan);
  loaded.delete("training");
  $("[data-training]").hidden = true;
}

async function trainModels() {
  if (!mlPlan) return;
  const ok = await run(`/api/projects/${projectId}/ml/train`, { plan: collectPlan() }, "Training finished.");
  if (!ok) return;
  loaded.delete("training");
  $("[data-training]").hidden = false;
  await loadFragment("training", true);
  $("[data-training]").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

// ------------------------------------------------------------------- export

function loadExport() {
  const s = state.stages;
  const base = `/p/${projectId}/download`;
  const items = [
    { needs: "clean", file: "bundle.zip", title: "Everything in one zip", text: "Cleaned data, the report, the plan, the cleaning script and, if trained, the model with model-ready train and test files." },
    { needs: "clean", file: "cleaned.csv", title: "Cleaned data (CSV)", text: "The table after your approved steps." },
    { needs: "raw", file: "report.html", title: "Report (HTML)", text: "A self-contained page with the profile before and after cleaning, every change, and model results." },
    { needs: "clean", file: "clean_data.py", title: "Cleaning script (Python)", text: "Repeats the cleaning on a new file of the same shape. Needs only pandas and numpy." },
    { needs: "clean", file: "cleaning_plan.json", title: "Cleaning plan (JSON)", text: "Re-apply it from the command line: python -m autoclean clean new.csv --plan plan.json -o out.csv" },
    { needs: "training", file: "model.joblib", title: "Trained model (joblib)", text: "The best model with its preprocessing, fitted on the training rows." },
    { needs: "training", file: "train.csv", title: "Model-ready training rows", text: "Encoded and scaled features plus the target." },
    { needs: "training", file: "test.csv", title: "Model-ready test rows", text: "Held-out rows, prepared with the training-set fit." },
  ];
  const stepName = { raw: "Explore", clean: "Clean", training: "Model" };
  $("[data-downloads]").replaceChildren(...items.map((item) => {
    const ready = s[item.needs];
    return h("li", { class: ready ? "" : "is-unavailable" },
      ready ? h("a", { href: `${base}/${item.file}`, download: "" }, item.title) : h("span", { class: "download-title" }, item.title),
      h("p", {}, ready ? item.text : `${item.text} Available after the ${stepName[item.needs]} step.`));
  }));
}

// -------------------------------------------------------------------- setup

function wire() {
  $$("[data-step]").forEach((button) => button.addEventListener("click", () => showStep(button.dataset.step)));
  $$("[data-goto]").forEach((button) => button.addEventListener("click", () => {
    showStep(button.dataset.goto);
    window.scrollTo({ top: 0 });
  }));
  $("[data-apply]").addEventListener("click", applyFixes);
  $("[data-clean-profile]").addEventListener("toggle", (event) => {
    if (event.target.open) loadFragment("eda-clean").catch((error) => showError(error.message));
  });
  $("[data-regenerate]").addEventListener("click", async () => {
    const ok = await run(`/api/projects/${projectId}/suggestions`, undefined, "Suggestions refreshed.");
    if (ok) await loadClean(true);
  });
  $$("[data-select]").forEach((button) => button.addEventListener("click", () => {
    $$(".fix [data-include]").forEach((box) => { box.checked = button.dataset.select === "all"; });
    updateCount();
  }));
  $("[data-build-plan]").addEventListener("click", buildPlan);
  $("[data-train]").addEventListener("click", trainModels);
  window.addEventListener("hashchange", () => {
    const step = location.hash.slice(1);
    if (STEPS.includes(step) && step !== currentStep) showStep(step);
  });
}

async function start() {
  await refresh();
  if (state.job && (state.job.status === "queued" || state.job.status === "running")) {
    await follow(state.job, null);
  } else if (state.job && state.job.status === "failed" && !state.stages.raw) {
    showError(state.job.error);
  }
  if (!state.stages.raw) {
    if (state.record_paths) showRecords();
    return;
  }
  const wanted = location.hash.slice(1);
  await showStep(STEPS.includes(wanted) ? wanted : (state.stages.clean ? "clean" : "explore"));
}

(async () => {
  try {
    catalog = await api("/api/operations");
    wire();
    await start();
  } catch (error) {
    showError(error instanceof ApiError ? error.message : "Something went wrong while loading this project.");
  }
})();
