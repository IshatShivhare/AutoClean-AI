import { api, fmt, h, toast } from "./core.js";

const dropzone = document.querySelector("[data-dropzone]");
const input = document.getElementById("file-input");
const progress = document.querySelector("[data-upload-progress]");
const fill = document.querySelector("[data-upload-fill]");
const message = document.querySelector("[data-upload-message]");
const aiBox = document.getElementById("opt-ai");
const samplesBox = document.getElementById("opt-samples");

function options() {
  return {
    ai_enabled: Boolean(aiBox && aiBox.checked && !aiBox.disabled),
    share_samples: Boolean(samplesBox && samplesBox.checked && !samplesBox.disabled),
  };
}

function syncSamples() {
  if (!samplesBox || !aiBox) return;
  samplesBox.disabled = aiBox.disabled || !aiBox.checked;
  if (samplesBox.disabled) samplesBox.checked = false;
}

function showProgress(fraction, text) {
  progress.hidden = false;
  fill.style.width = `${Math.round(fraction * 100)}%`;
  message.textContent = text;
}

function upload(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const opts = options();
  form.append("ai_enabled", String(opts.ai_enabled));
  form.append("share_samples", String(opts.share_samples));

  const request = new XMLHttpRequest();
  request.open("POST", "/api/projects");
  request.setRequestHeader("X-Requested-With", "AutoClean");
  request.responseType = "json";
  request.upload.addEventListener("progress", (event) => {
    if (event.lengthComputable) showProgress(event.loaded / event.total, `Uploading ${file.name}…`);
  });
  request.addEventListener("load", () => {
    const data = request.response || {};
    if (request.status >= 200 && request.status < 300 && data.project) {
      showProgress(1, "Uploaded. Opening the workspace…");
      window.location.assign(`/p/${data.project.id}`);
    } else {
      progress.hidden = true;
      toast(data.error || `Upload failed (${request.status}).`, "error");
    }
  });
  request.addEventListener("error", () => {
    progress.hidden = true;
    toast("The upload did not reach the server. Check your connection and try again.", "error");
  });
  showProgress(0, `Uploading ${file.name}…`);
  request.send(form);
}

dropzone.addEventListener("click", () => input.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    input.click();
  }
});
input.addEventListener("change", () => upload(input.files[0]));
["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (event) => {
  event.preventDefault();
  dropzone.classList.add("is-dragging");
}));
["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, () => dropzone.classList.remove("is-dragging")));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  upload(event.dataTransfer.files[0]);
});
aiBox?.addEventListener("change", syncSamples);
syncSamples();

document.querySelector("[data-sample]")?.addEventListener("click", async (event) => {
  event.target.disabled = true;
  try {
    const data = await api("/api/projects/sample", { method: "POST", json: options() });
    window.location.assign(`/p/${data.project.id}`);
  } catch (error) {
    toast(error.message, "error");
    event.target.disabled = false;
  }
});

function stageLabel(project) {
  const s = project.stages;
  if (s.training) return "Model trained";
  if (s.clean) return "Cleaned";
  if (s.raw) return "Profiled";
  if (s.records) return "Waiting for record choice";
  return project.job && project.job.status === "failed" ? "Could not be read" : "Processing";
}

async function loadProjects() {
  const list = document.querySelector("[data-projects]");
  const empty = document.querySelector("[data-projects-empty]");
  try {
    const { projects } = await api("/api/projects");
    empty.hidden = projects.length > 0;
    list.replaceChildren(...projects.map((project) => {
      const summary = project.clean_summary || project.raw_summary;
      const size = summary ? `${fmt.int(summary.rows)} rows, ${summary.columns} columns` : "";
      const remove = h("button", {
        type: "button",
        class: "link-button danger",
        "aria-label": `Delete ${project.name}`,
        onclick: async () => {
          if (!window.confirm(`Delete ${project.name} and all its results?`)) return;
          try {
            await api(`/api/projects/${project.id}`, { method: "DELETE" });
            toast(`Deleted ${project.name}.`);
            loadProjects();
          } catch (error) {
            toast(error.message, "error");
          }
        },
      }, "Delete");
      return h("li", { class: "project" },
        h("a", { href: `/p/${project.id}`, class: "project-name" }, project.name),
        h("span", { class: "project-meta" }, [stageLabel(project), size, fmt.ago(project.updated_at)].filter(Boolean).join(", ")),
        remove);
    }));
  } catch (error) {
    toast(error.message, "error");
  }
}

loadProjects();
