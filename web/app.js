const byId = (id) => document.getElementById(id);
const state = { scale: "4", content: "photo", files: [] };

async function loadDevice() {
  try {
    const r = await fetch("/api/device");
    const d = await r.json();
    byId("device").textContent = (d.device || "unknown").toUpperCase();
  } catch {
    byId("device").textContent = "OFFLINE";
  }
}

function setupSeg(segId, key) {
  const seg = byId(segId);
  seg.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    for (const b of seg.querySelectorAll(".seg-btn")) {
      b.classList.toggle("is-active", b === btn);
    }
    state[key] = btn.dataset.value;
  });
}

function setFiles(list) {
  state.files = Array.from(list || []);
  const dz = byId("dropzone");
  const thumb = byId("dzThumb");
  if (state.files.length) {
    byId("runBtn").disabled = false;
    dz.classList.add("has-file");
    byId("dzTitle").textContent =
      state.files.length === 1 ? state.files[0].name : state.files.length + " IMAGES QUEUED";
    byId("dzHint").textContent = "click to change · or drop new files";
    const reader = new FileReader();
    reader.onload = () => { thumb.src = reader.result; thumb.hidden = false; };
    reader.readAsDataURL(state.files[0]);
  } else {
    byId("runBtn").disabled = true;
    dz.classList.remove("has-file");
    thumb.hidden = true;
    byId("dzTitle").textContent = "DROP IMAGE(S)";
    byId("dzHint").textContent = "or click to browse · png / jpg / webp";
  }
}

function renderLog(files) {
  const log = byId("log");
  log.replaceChildren();
  for (const f of files) {
    const row = document.createElement("li");
    row.className = "log-row is-" + f.status;
    const name = document.createElement("span");
    name.className = "log-name";
    name.textContent = f.name;
    const st = document.createElement("span");
    st.className = "log-st";
    st.textContent = f.error ? f.status.toUpperCase() + " · " + f.error : f.status.toUpperCase();
    row.append(name, st);
    log.appendChild(row);
  }
}

async function pollJob(jobId) {
  while (true) {
    const s = await (await fetch("/api/jobs/" + jobId)).json();
    const pct = Math.round((s.progress || 0) * 100);
    byId("bar").style.width = pct + "%";
    byId("pct").textContent = pct + "%";
    renderLog(s.files || []);
    if (s.status === "done") return s;
    await new Promise((r) => setTimeout(r, 400));
  }
}

function showResult(jobId, doneCount) {
  const url = "/api/jobs/" + jobId + "/result";
  const dl = byId("download");
  const img = byId("resultImg");
  const result = byId("result");
  dl.href = url;
  if (doneCount === 1) {
    dl.textContent = "↓  DOWNLOAD";
    img.onload = () => {
      byId("resultCap").textContent = "OUTPUT · " + img.naturalWidth + "×" + img.naturalHeight;
    };
    img.src = url + "?t=" + Date.now();
    img.hidden = false;
    result.hidden = false;
  } else if (doneCount > 1) {
    img.hidden = true;
    dl.textContent = "↓  DOWNLOAD " + doneCount + " IMAGES (.zip)";
    byId("resultCap").textContent = "BATCH · " + doneCount + " FILES";
    result.hidden = false;
  }
}

async function run() {
  if (!state.files.length) return;
  byId("output").hidden = false;
  byId("result").hidden = true;
  byId("bar").style.width = "0%";
  byId("pct").textContent = "0%";
  const btn = byId("runBtn");
  btn.disabled = true;
  btn.classList.add("is-busy");

  const fd = new FormData();
  for (const f of state.files) fd.append("files", f);
  fd.append("scale", state.scale);
  fd.append("content", state.content);

  let resp = null;
  try {
    resp = await fetch("/api/jobs", { method: "POST", body: fd });
  } catch (_) {
    resp = null;
  }
  if (!resp || !resp.ok) {
    renderLog([{ name: "request", status: "error", error: resp ? "HTTP " + resp.status : "network error" }]);
    btn.disabled = false;
    btn.classList.remove("is-busy");
    return;
  }
  const { job_id } = await resp.json();
  const s = await pollJob(job_id);
  const doneCount = (s.files || []).filter((f) => f.status === "done").length;
  showResult(job_id, doneCount);
  btn.disabled = false;
  btn.classList.remove("is-busy");
}

function setupDropzone() {
  const dz = byId("dropzone");
  const input = byId("files");
  input.addEventListener("change", () => setFiles(input.files));
  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("is-drag"); }));
  ["dragleave", "dragend", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("is-drag"); }));
  dz.addEventListener("drop", (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) {
      try { input.files = files; } catch (_) { /* read-only in some browsers */ }
      setFiles(files);
    }
  });
}

setupSeg("scaleSeg", "scale");
setupSeg("contentSeg", "content");
setupDropzone();
byId("runBtn").addEventListener("click", run);
loadDevice();
