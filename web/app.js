const byId = (id) => document.getElementById(id);

async function loadDevice() {
  try {
    const response = await fetch("/api/device");
    const data = await response.json();
    byId("device").textContent = data.device;
  } catch {
    byId("device").textContent = "unknown";
  }
}

function renderFiles(files) {
  const list = byId("files-list");
  list.replaceChildren();
  for (const file of files) {
    const item = document.createElement("li");
    const suffix = file.error ? ` — ${file.error}` : "";
    item.textContent = `${file.name}: ${file.status}${suffix}`;
    list.appendChild(item);
  }
}

async function pollJob(jobId) {
  while (true) {
    const status = await (await fetch(`/api/jobs/${jobId}`)).json();
    byId("bar").value = status.progress;
    byId("pct").textContent = Math.round(status.progress * 100) + "%";
    renderFiles(status.files);
    if (status.status === "done") return;
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
}

byId("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = byId("files").files;
  if (!files.length) return;

  const form = new FormData();
  for (const file of files) form.append("files", file);
  form.append("scale", byId("scale").value);
  form.append("content", byId("content").value);

  byId("status").hidden = false;
  byId("download").hidden = true;
  byId("bar").value = 0;

  const response = await fetch("/api/jobs", { method: "POST", body: form });
  if (!response.ok) {
    renderFiles([{ name: "upload", status: "error", error: `request failed (${response.status})` }]);
    return;
  }
  const { job_id } = await response.json();
  await pollJob(job_id);

  const download = byId("download");
  download.href = `/api/jobs/${job_id}/result`;
  download.hidden = false;
});

loadDevice();
