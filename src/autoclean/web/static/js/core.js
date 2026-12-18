// Shared helpers. Every piece of untrusted text goes into the DOM via textContent.

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.status = status;
  }
}

const HEADERS = { "X-Requested-With": "AutoClean", Accept: "application/json" };

export async function api(path, { method = "GET", json, form } = {}) {
  const headers = { ...HEADERS };
  let body;
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  } else if (form) {
    body = form;
  }
  let response;
  try {
    response = await fetch(path, { method, headers, body, credentials: "same-origin" });
  } catch {
    throw new ApiError("Could not reach the server. Check that it is still running, then try again.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new ApiError(data.error || `The request failed (${response.status}).`, response.status);
  }
  return data;
}

export async function fetchFragment(path) {
  const response = await fetch(path, { credentials: "same-origin" });
  if (!response.ok) throw new ApiError("Could not load this section.", response.status);
  return response.text();
}

/** Tiny element builder: h("p", {class: "x"}, "text", child). */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = value;
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else if (key in el && typeof value !== "string") el[key] = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

export function toast(message, kind = "info") {
  const box = document.getElementById("toasts");
  if (!box) return;
  const item = h("div", { class: `toast toast-${kind}`, role: kind === "error" ? "alert" : "status" }, message);
  box.append(item);
  setTimeout(() => item.classList.add("toast-leaving"), kind === "error" ? 7000 : 4000);
  setTimeout(() => item.remove(), kind === "error" ? 7400 : 4400);
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Poll a background job until it finishes; throws ApiError when it fails. */
export async function waitForJob(job, onUpdate) {
  let current = job;
  let delay = 500;
  while (current.status === "queued" || current.status === "running") {
    onUpdate?.(current);
    await sleep(delay);
    delay = Math.min(1500, delay + 150);
    current = (await api(`/api/jobs/${current.id}`)).job;
  }
  onUpdate?.(current);
  if (current.status === "failed") throw new ApiError(current.error || "The task failed.");
  return current;
}

export const fmt = {
  int(value) {
    return value === null || value === undefined ? "—" : Number(value).toLocaleString();
  },
  ago(seconds) {
    const diff = Math.max(0, Date.now() / 1000 - seconds);
    if (diff < 60) return "just now";
    if (diff < 3600) return `${Math.round(diff / 60)} min ago`;
    if (diff < 86400) return `${Math.round(diff / 3600)} h ago`;
    return new Date(seconds * 1000).toLocaleDateString();
  },
};

/** Spreadsheet-style preview with row numbers; missing cells are labelled, not blank. */
export function renderSheet(container, data) {
  const head = h("thead", {}, h("tr", {},
    h("th", { class: "row-no", scope: "col" }, h("span", { class: "visually-hidden" }, "Row")),
    data.columns.map((name, i) => h("th", { scope: "col", title: data.dtypes[i] }, name)),
  ));
  const body = h("tbody", {}, data.rows.map((row, r) => h("tr", {},
    h("th", { class: "row-no", scope: "row" }, String(data.offset + r + 1)),
    row.map((value) => value === null
      ? h("td", { class: "cell-missing" }, "missing")
      : h("td", {}, value)),
  )));
  const caption = h("caption", { class: "sheet-caption" },
    `Showing rows ${fmt.int(data.offset + 1)}–${fmt.int(data.offset + data.rows.length)} of ${fmt.int(data.total)}`);
  container.replaceChildren(h("div", { class: "sheet", tabindex: "0", role: "region", "aria-label": "Data preview" },
    h("table", {}, caption, head, body)));
}
