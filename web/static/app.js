"use strict";

const $ = (id) => document.getElementById(id);
const IMAGE_RE = /\.(jpe?g|png|webp|tiff?|bmp|gif|avif|jfif|ico)$/i;
const DOCUMENT_RE = /\.(docx?|pdf|odt|rtf|pptx?|odp)$/i;

let files = [];

let jobId = "";
let saveJobTraining = false;
let revisingExport = false;
let slots = [];
let cursor = 0;
let picks = {};
let manual = {};
let schedule;
let legacyServer = false;
let scheduleDirty = false;
let slotFilter = "all";
let slotQuery = "";

let trainFiles = [];
let trainSamples = [];
let catalogItems = [];
let mcpData = null;
let trainingPollTimer = null;
let trainingRetries = 0;

let datasetFilter = "all";
const pageSize = 48;
let datasetTotal = 0;
let datasetRequest;
let searchTimer;

let workTimerId = null;
let workStartTs = 0;
let previewPollId = null;
let previewPhaseId = null;
const TEL_MAX_POINTS = 36;
const ramHistory = [];
const cpuHistory = [];

let lightboxState = null;

const DEFAULT_ENGINE = "decider";
const ENGINE_RAM = {
  decider: { max: "5,1", maxNum: 5.1, label: "Mistral + Decider XHigh", detail: "Decider 4B Q4: 5,0 GB · Mistral/texto: 3,8 GB" },
  decider_low: { max: "3,9", maxNum: 3.9, label: "Mistral + Decider Low", detail: "Mistral/texto: 3,8 GB · Decider 2B Q4: 2,9 GB" },
};
const DEFAULTS = {
  decider_profile: "equilibrado",
  use_trained: false,
  dedupe: true,
  pdf_protect: true,
};
const VALUE_IDS = ["decider_profile"];
const CHECK_IDS = ["use_trained", "dedupe", "pdf_protect"];

let toastTimer = null;
function showToast(text) {
  const el = $("toast");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.hidden = true;
  }, 3200);
}

function message(id, text) {
  const el = $(id);
  if (el) el.textContent = text || "";
}

function storage(area, method, ...args) {
  try {
    return window[area][method](...args);
  } catch {
    if (method === "setItem") showToast("No se pudo guardar en el navegador. Mantén esta pestaña abierta.");
    return null;
  }
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function icon(id) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 24 24");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#" + id);
  svg.append(use);
  return svg;
}

function emptyState(text, action, callback) {
  const block = element("div", undefined, "empty-state");
  const button = element("button", action, "outline");
  button.type = "button";
  button.onclick = callback;
  block.append(icon("folder"), element("p", text), button);
  return block;
}

async function api(url, init = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), init.body instanceof FormData ? 600000 : 60000);
  const signal = init.signal ? AbortSignal.any([controller.signal, init.signal]) : controller.signal;
  try {
    const res = await fetch(url, { ...init, signal });
    const data = await res.json();
    if (!res.ok) {
      const error = Error(typeof data.error === "string" ? data.error : "La operación no se pudo completar.");
      error.status = res.status;
      throw error;
    }
    if (!data || typeof data !== "object") throw Error();
    return data;
  } catch (error) {
    if (error.status || init.signal?.aborted) throw error;
    const failure = Error(
      controller.signal.aborted
        ? "La operación tarda más de lo esperado. Comprueba su estado antes de repetirla."
        : "No se pudo conectar con DocuForma. Comprueba que siga abierto y vuelve a intentarlo.",
    );
    failure.offline = true;
    throw failure;
  } finally {
    clearTimeout(timeout);
  }
}

// ==================== TEMA OSCURO / CLARO ====================
function applyTheme(theme) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  const sun = $("theme-icon-sun");
  const moon = $("theme-icon-moon");
  if (sun && moon) {
    sun.toggleAttribute("hidden", next === "light");
    moon.toggleAttribute("hidden", next === "dark");
  }
  const meta = $("meta-theme-color");
  if (meta) meta.content = next === "light" ? "#f3f5fa" : "#0e1422";
  const btn = $("theme-toggle");
  if (btn) {
    btn.title = next === "dark" ? "Cambiar a modo claro" : "Cambiar a modo oscuro";
    btn.setAttribute("aria-label", btn.title);
  }
}

function initTheme() {
  const current = document.documentElement.dataset.theme || "light";
  applyTheme(current);
  const btn = $("theme-toggle");
  if (btn) {
    btn.onclick = () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
      storage("localStorage", "setItem", "docuforma.theme", next);
      showToast(next === "dark" ? "Modo oscuro activado." : "Modo claro activado.");
    };
  }
}

// ==================== VISTAS Y TEMPORIZADOR ====================
function startWorkTimer() {
  stopWorkTimer();
  workStartTs = Date.now();
  message("work-timer", "00:00");
  workTimerId = setInterval(() => {
    const secs = Math.floor((Date.now() - workStartTs) / 1000);
    const mm = String(Math.floor(secs / 60)).padStart(2, "0");
    const ss = String(secs % 60).padStart(2, "0");
    message("work-timer", `${mm}:${ss}`);
  }, 1000);
}

function stopWorkTimer() {
  if (workTimerId) {
    clearInterval(workTimerId);
    workTimerId = null;
  }
}

function formatGb(val) {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  return val.toFixed(2).replace(".", ",") + " GB";
}

function renderSparkline(lineId, areaId, values, maxVal) {
  const lineEl = $(lineId);
  const areaEl = $(areaId);
  if (!lineEl || !areaEl || !values.length) return;
  const w = 240;
  const h = 44;
  const pad = 3;
  const ceil = Math.max(maxVal, 1);
  const step = values.length > 1 ? w / (TEL_MAX_POINTS - 1) : 0;
  const startX = values.length > 1 ? w - (values.length - 1) * step : w;
  const pts = values.map((v, i) => {
    const x = values.length === 1 ? w : startX + i * step;
    const norm = Math.max(0, Math.min(1, v / ceil));
    const y = h - pad - norm * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  if (values.length === 1) {
    const y = pts[0].split(",")[1];
    lineEl.setAttribute("d", `M0,${y} L${w},${y}`);
    areaEl.setAttribute("d", `M0,${h} L0,${y} L${w},${y} L${w},${h} Z`);
    return;
  }
  lineEl.setAttribute("d", "M" + pts.join(" L"));
  const firstX = startX.toFixed(1);
  areaEl.setAttribute("d", `M${firstX},${h} L` + pts.join(" L") + ` L${w},${h} Z`);
}

function resetTelemetry() {
  ramHistory.length = 0;
  cpuHistory.length = 0;
  for (const id of ["spark-ram-line", "spark-ram-area", "spark-cpu-line", "spark-cpu-area"]) {
    $(id)?.setAttribute("d", "");
  }
  message("tel-ram-pct", "—%");
  message("tel-ram-proc", "— GB");
  message("tel-ram-sys", "Sistema: — / — GB");
  message("tel-ram-free", "Libre: — GB");
  message("tel-cpu-threads", "— hilos");
  message("tel-cpu-val", "—%");
  message("tel-cpu-load", "Carga: —");
  message("tel-work-progress", "Esperando progreso…");
  if ($("tel-ram-bar")) $("tel-ram-bar").style.width = "0%";
  if ($("tel-work-bar")) {
    $("tel-work-bar").style.width = "0%";
    $("tel-work-bar").classList.remove("indeterminate");
  }
  if ($("proc-counter")) $("proc-counter").hidden = true;
}

function pushTelemetry(tel, engineKey) {
  if (!tel || !tel.ram || !tel.cpu) return;
  const engInfo = ENGINE_RAM[engineKey] || ENGINE_RAM[DEFAULT_ENGINE];
  const ram = tel.ram;
  const cpu = tel.cpu;
  const wl = tel.workload || {};
  const capGb = ram.model_max_gb || engInfo.maxNum;

  ramHistory.push(ram.used_gb);
  cpuHistory.push(cpu.percent);
  if (ramHistory.length > TEL_MAX_POINTS) ramHistory.shift();
  if (cpuHistory.length > TEL_MAX_POINTS) cpuHistory.shift();

  message("tel-ram-pct", `${Math.round(ram.percent)}%`);
  message("tel-ram-proc", formatGb(wl.active ? wl.rss_gb : ram.process_gb));
  message("tel-ram-cap", wl.active ? `/ ${capGb.toFixed(1).replace(".", ",")} GB máx. motor` : `servidor · máx. ${capGb.toFixed(1).replace(".", ",")} GB`);
  message("tel-ram-sys", `Sistema: ${formatGb(ram.used_gb)} / ${formatGb(ram.total_gb)}`);
  message("tel-ram-free", `Libre: ${formatGb(ram.available_gb)}`);
  renderSparkline("spark-ram-line", "spark-ram-area", ramHistory, ram.total_gb);
  if ($("tel-ram-bar")) $("tel-ram-bar").style.width = `${Math.max(2, Math.min(100, ram.percent))}%`;

  const threadsText = wl.active ? `${wl.threads || 0} hilos` : `${cpu.cores || 1} núcleos`;
  message("tel-cpu-threads", threadsText);
  message("tel-cpu-val", `${Math.round(cpu.percent)}%`);
  message("tel-cpu-sub", wl.active ? `CPU · proc ${Math.round(wl.cpu_percent || 0)}%` : "CPU del sistema");
  message("tel-cpu-load", cpu.load_1m !== null && cpu.load_1m !== undefined ? `Carga: ${cpu.load_1m}` : "Carga: —");
  renderSparkline("spark-cpu-line", "spark-cpu-area", cpuHistory, 100);

  const workBar = $("tel-work-bar");
  const counter = $("proc-counter");
  if (wl.done !== null && wl.done !== undefined && wl.total) {
    const pct = Math.max(0, Math.min(100, wl.percent ?? Math.round((wl.done / wl.total) * 100)));
    message("tel-work-progress", `Progreso: ${wl.done} / ${wl.total} fotos (${Math.round(pct)}%)`);
    if (workBar) {
      workBar.classList.remove("indeterminate");
      workBar.style.width = `${pct}%`;
    }
    if (counter) {
      counter.hidden = false;
      message("proc-counter-text", `${wl.done} / ${wl.total}`);
    }
  } else {
    message("tel-work-progress", wl.active ? `Fase activa: ${wl.label}` : "Sin proceso de IA activo");
    if (workBar) {
      workBar.classList.toggle("indeterminate", Boolean(wl.active) && !$("working").classList.contains("finished"));
      if (!wl.active) workBar.style.width = "0%";
    }
    if (counter) counter.hidden = true;
  }
}

function stopPreviewMode() {
  if (previewPollId) {
    clearInterval(previewPollId);
    previewPollId = null;
  }
  if (previewPhaseId) {
    clearInterval(previewPhaseId);
    previewPhaseId = null;
  }
  $("working").classList.remove("is-preview");
  $("exit-preview").hidden = true;
}

function workStage(mode, previews = [], engineKey = "") {
  const eng = ENGINE_RAM[engineKey || $("engine")?.value] || ENGINE_RAM[DEFAULT_ENGINE];
  $("working").dataset.mode = mode;
  $("working").classList.remove("finished");
  $("review-now").hidden = true;
  message("proc-status-label", mode === "export" ? "Exportando" : "En ejecución");
  message("proc-engine-pill", eng.label);
  const stack = $("sorting-photos");
  stack.replaceChildren();
  const sources = previews.slice(0, 5);
  for (const url of sources) {
    const img = element("img");
    img.alt = "";
    img.src = url;
    img.onerror = () => img.replaceWith(icon("images"));
    stack.append(img);
  }
  if (!stack.childElementCount) {
    for (const id of mode === "export" ? ["file", "file-check", "files"] : ["images", "server", "wifi"])
      stack.append(icon(id));
  }
  message("work-title", mode === "export" ? "Creando el informe" : "Clasificando fotografías");
  $("work-steps").hidden = mode === "export";
  if (mode !== "export") updateWorkPhase("");
}

function updateWorkPhase(msg) {
  const phase = /completad|recomendaciones listas/i.test(msg)
    ? 3
    : /decider|validando|revisando|descartando|comprobando/i.test(msg)
      ? 2
      : /comparando|mixtral|clasific|analizando|embeddings/i.test(msg)
        ? 1
        : 0;
  $("work-steps")
    .querySelectorAll("li")
    .forEach((el, i) => {
      el.classList.toggle("active", i === phase);
      el.classList.toggle("complete", i < phase);
    });
}

async function finishClassification(job) {
  const matches = job.slots.filter((slot) => slot.candidates.length);
  const pictures = new Set(matches.flatMap((slot) => slot.candidates.slice(0, 4).map((photo) => photo.url)));
  if (pictures.size) workStage("classify", [...pictures], job.engine);
  $("working").classList.add("finished");
  stopWorkTimer();
  message("proc-status-label", "Completado");
  message("work-title", "Clasificación completada");
  message(
    "job-message",
    `${job.count} ${job.count === 1 ? "foto analizada" : "fotos analizadas"} · ${matches.length} de ${job.slots.length} fichas con propuestas`,
  );
  if ($("tel-work-bar")) {
    $("tel-work-bar").classList.remove("indeterminate");
    $("tel-work-bar").style.width = "100%";
  }
  $("work-steps")
    .querySelectorAll("li")
    .forEach((el) => {
      el.classList.remove("active");
      el.classList.add("complete");
    });
  $("review-now").hidden = false;
  await new Promise((resolve) => {
    const timer = setTimeout(resolve, matchMedia("(prefers-reduced-motion: reduce)").matches ? 450 : 1700);
    $("review-now").onclick = () => {
      clearTimeout(timer);
      resolve();
    };
  });
  $("review-now").onclick = null;
}

async function startPreviewWorking() {
  stopPreviewMode();
  resetTelemetry();
  setView("workflow");
  const engKey = $("engine")?.value || DEFAULT_ENGINE;
  workStage("classify", [], engKey);
  $("working").classList.add("is-preview");
  $("exit-preview").hidden = false;
  message("proc-status-label", "Vista previa · sin ejecutar IA");
  message("work-title", "Clasificando fotografías");
  message("job-message", "Simulación visual con telemetría real de RAM y CPU del equipo.");
  screen("working");

  const steps = [
    { msg: "Leyendo las fichas del documento…", done: 0, total: 48, phase: 0 },
    { msg: "Mistral · analizando similitud visual y nombres…", done: 12, total: 48, phase: 1 },
    { msg: "Decider está revisando las fotos (28/48)…", done: 28, total: 48, phase: 2 },
    { msg: "Decider está revisando las fotos (44/48)…", done: 44, total: 48, phase: 2 },
  ];
  let idx = 1;
  const applyStep = () => {
    const s = steps[idx % steps.length];
    message("job-message", s.msg);
    updateWorkPhase(s.msg);
    if ($("proc-counter")) {
      $("proc-counter").hidden = false;
      message("proc-counter-text", `${s.done} / ${s.total}`);
    }
    const workBar = $("tel-work-bar");
    if (workBar) {
      workBar.classList.remove("indeterminate");
      workBar.style.width = `${Math.round((s.done / s.total) * 100)}%`;
    }
    message("tel-work-progress", `Vista previa: ${s.done} / ${s.total} fotos (${Math.round((s.done / s.total) * 100)}%)`);
  };
  applyStep();
  previewPhaseId = setInterval(() => {
    idx++;
    applyStep();
  }, 3200);

  const pollTel = async () => {
    try {
      const tel = await api("/api/system/telemetry?engine=" + encodeURIComponent(engKey));
      pushTelemetry(
        {
          ...tel,
          workload: {
            ...tel.workload,
            active: false,
          },
        },
        engKey,
      );
      const s = steps[idx % steps.length];
      message("tel-work-progress", `Vista previa: ${s.done} / ${s.total} fotos (${Math.round((s.done / s.total) * 100)}%)`);
      const workBar = $("tel-work-bar");
      if (workBar) {
        workBar.classList.remove("indeterminate");
        workBar.style.width = `${Math.round((s.done / s.total) * 100)}%`;
      }
      if ($("proc-counter")) {
        $("proc-counter").hidden = false;
        message("proc-counter-text", `${s.done} / ${s.total}`);
      }
    } catch {
      // Silencioso en modo vista previa si la red parpadea.
    }
  };
  pollTel();
  previewPollId = setInterval(pollTel, 1200);
}

function setView(view) {
  const isTrain = view === "training";
  $("view-workflow").hidden = isTrain;
  $("view-training").hidden = !isTrain;
  $("nav-workflow").classList.toggle("active", !isTrain);
  $("nav-training").classList.toggle("active", isTrain);
  $("nav-workflow").setAttribute("aria-pressed", String(!isTrain));
  $("nav-training").setAttribute("aria-pressed", String(isTrain));
  if (isTrain) {
    loadTrainingState();
  }
  window.scrollTo({ top: 0, behavior: "auto" });
}

function screen(id) {
  for (const name of ["setup", "working", "review", "done"]) {
    $(name).hidden = name !== id;
  }
  const heading = $(id).querySelector("h1");
  if (heading && !$("view-workflow").hidden) {
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
  $("connection-retry").hidden = true;
  if (id === "working") startWorkTimer();
  else stopWorkTimer();
  window.scrollTo({ top: 0, behavior: "auto" });
}

function persist() {
  if (jobId) {
    storage(
      "sessionStorage",
      "setItem",
      "docuforma.job",
      JSON.stringify({ jobId, cursor, picks, manual, saveJobTraining, revisingExport }),
    );
  }
}

function currentSettings() {
  const out = {};
  for (const id of VALUE_IDS) out[id] = $(id).value;
  for (const id of CHECK_IDS) out[id] = $(id).checked;

  return out;
}

function updateSummaryConfig() {
  const eng = $("engine")?.value || DEFAULT_ENGINE;
  const ram = ENGINE_RAM[eng] || ENGINE_RAM[DEFAULT_ENGINE];
  $("decider_profile").disabled = false;
  $("engine-ram-indicator").title = ram.detail;
  message("privacy-note", "Las fotos se procesan íntegramente en este equipo.");
  message("engine-ram-text", `Hasta ${ram.max} GB de RAM`);
  const profile = $("decider_profile").selectedOptions[0].textContent.toLowerCase();
  message("summary-config", "Revisión " + profile);
}

let storedSettings = {};

function applySettings(values) {
  for (const [id, fallback] of Object.entries(DEFAULTS)) {
    const input = $(id);
    const value = values[id] ?? fallback;
    if (CHECK_IDS.includes(id)) input.checked = value === true || value === "true";
    else {
      input.value = String(value);
      if (!input.value) input.value = fallback;
    }
  }
  $("engine").value = values.engine || DEFAULT_ENGINE;
  if (!$("engine").value) $("engine").value = DEFAULT_ENGINE;
  syncEngine();
}

function initSettings() {
  const dialog = $("settings");
  const form = dialog.querySelector("form");
  const saved = Object.fromEntries(
    [...Object.keys(DEFAULTS), "engine"].map((id) => [
      id,
      storage("localStorage", "getItem", "docuforma." + id),
    ]),
  );
  applySettings(saved);
  storedSettings = { ...currentSettings(), engine: $("engine").value };
  $("engine").onchange = syncEngine;
  $("mcp-details").ontoggle = () => {
    if ($("mcp-details").open) loadMcpStatus();
  };
  $("reset-settings").onclick = () => applySettings(DEFAULTS);
  $("close-settings").onclick = () => dialog.close();
  form.onsubmit = (event) => {
    event.preventDefault();
    for (const id of VALUE_IDS) if (!$(id).reportValidity()) return;
    storedSettings = { ...currentSettings(), engine: $("engine").value };
    let savedAll = true;
    for (const [id, value] of Object.entries(storedSettings)) {
      if (storage("localStorage", "setItem", "docuforma." + id, value) === null) savedAll = false;
    }
    dialog.close();
    showToast(
      savedAll ? "Ajustes locales guardados." : "Ajustes aplicados. El navegador no pudo guardarlos todos.",
    );
  };
  dialog.addEventListener("close", () => {
    applySettings(storedSettings);
    $("technical").open = false;
    $("mcp-details").open = false;
    dialog.scrollTop = 0;
  });
}

// ==================== LIGHTBOX INTERACTIVO ====================
$("lightbox-img").onload = () => $("lightbox-img").classList.add("loaded");

function renderLightbox() {
  if (!lightboxState) return;
  const { items, index, slot } = lightboxState;
  const item = items[index];
  if (!item) return;

  $("lightbox-title").textContent = item.title || item.name || "Vista ampliada";
  $("lightbox-img").alt = item.title || item.name || "Foto ampliada";
  const url = item.url;
  $("lightbox-img").classList.remove("loaded");
  $("lightbox-img").src = url.includes("?") ? url + "&full=1" : url + "?full=1";

  const metaEl = $("lightbox-meta");
  const actionsEl = $("lightbox-actions");

  if (slot) {
    metaEl.textContent = `Opción ${index + 1} de ${items.length}`;
    metaEl.hidden = false;
    actionsEl.hidden = false;
    $("lightbox-prev").disabled = index <= 0;
    $("lightbox-next").disabled = index >= items.length - 1;
    const isPicked = picks[slot.id]?.id === item.id;
    $("lightbox-choose").replaceChildren(
      icon("check"),
      isPicked && !picks[slot.id].bulk ? "Ya seleccionada" : "Elegir esta foto",
    );
  } else {
    metaEl.hidden = true;
    actionsEl.hidden = true;
  }
}

function openLightbox(url, title, reviewCtx = null) {
  if (reviewCtx) {
    lightboxState = reviewCtx;
  } else {
    lightboxState = { items: [{ url, title }], index: 0, slot: null };
  }
  renderLightbox();
  $("lightbox").showModal();
}

$("lightbox-close").onclick = () => $("lightbox").close();
$("lightbox").addEventListener("close", () => {
  lightboxState = null;
});
$("lightbox").addEventListener("click", (e) => {
  if (e.target === $("lightbox")) $("lightbox").close();
});
$("lightbox-prev").onclick = () => {
  if (!lightboxState || lightboxState.index <= 0) return;
  lightboxState.index--;
  renderLightbox();
};
$("lightbox-next").onclick = () => {
  if (!lightboxState || lightboxState.index >= lightboxState.items.length - 1) return;
  lightboxState.index++;
  renderLightbox();
};
$("lightbox-choose").onclick = () => {
  if (!lightboxState?.slot) return;
  const candidate = lightboxState.items[lightboxState.index];
  const slot = lightboxState.slot;
  $("lightbox").close();
  choose(candidate, slot);
};

// ==================== DRAG & DROP HELPERS ====================
function bindDropzone(el, onFiles) {
  if (!el) return;
  const prevent = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  ["dragenter", "dragover"].forEach((ev) =>
    el.addEventListener(ev, (e) => {
      prevent(e);
      el.classList.add("dragover");
    }),
  );
  ["dragleave", "drop"].forEach((ev) =>
    el.addEventListener(ev, (e) => {
      prevent(e);
      if (ev === "dragleave" && el.contains(e.relatedTarget)) return;
      el.classList.remove("dragover");
    }),
  );
  el.addEventListener("drop", (e) => {
    const dropped = [...(e.dataTransfer?.files || [])];
    if (dropped.length) onFiles(dropped);
  });
}

// ==================== FLUJO DE REVISIÓN ====================
function available(slot, candidate) {
  return !Object.entries(picks).some(
    ([id, item]) =>
      Number(id) !== slot.id &&
      (candidate.id === item.id || (candidate.identity && item.identity === candidate.identity)),
  );
}

let learningResult;

function updatePendingBadge(pending) {
  const badge = $("nav-pending-badge");
  badge.textContent = String(pending);
  badge.hidden = pending === 0;
}

function confirmedPhotos() {
  if (!saveJobTraining) return {};
  return Object.fromEntries(
    Object.entries(picks)
      .filter(([, photo]) => !photo.bulk)
      .map(([id, photo]) => [id, photo.id]),
  );
}

function showLearningResult(result) {
  learningResult = result;
  $("retry-save").hidden = result?.status !== "error";
  let text = "No se han guardado fotos para aprender.";
  if (result?.status === "saved") {
    text =
      result.count === 1
        ? "1 foto guardada para aprender."
        : `${result.count} fotos guardadas para aprender.`;
    text += schedule?.enabled
      ? ` Horario diario a las ${schedule.time}.`
      : "Puedes programar el entrenamiento en Aprendizaje.";
  } else if (result?.status === "error") {
    text = "El informe está listo, pero no se han podido guardar las fotos para aprender.";
  } else if (saveJobTraining && !Object.keys(confirmedPhotos()).length) {
    text = "Las propuestas sin confirmar no se guardan para aprender.";
  }
  message("done-train-msg", text);
}

$("retry-save").onclick = async () => {
  $("retry-save").disabled = true;
  try {
    showLearningResult(await api("/api/jobs/" + jobId + "/retry-training", { method: "POST" }));
    loadTrainingState();
  } catch (error) {
    showToast(error.message);
  } finally {
    $("retry-save").disabled = false;
  }
};

// Una foto elegida manualmente o preasignada siempre tiene sitio entre las cuatro opciones.
function choicesFor(slot) {
  const picked = picks[slot.id];
  const options = new Map();
  for (const photo of [...(manual[slot.id] || [])].reverse().concat(slot.candidates)) {
    const key = photo.identity || photo.id;
    if (available(slot, photo) && (!options.has(key) || picked?.id === photo.id)) options.set(key, photo);
    if (options.size === 4) break;
  }
  if (picked) options.set(picked.identity || picked.id, picked);
  const items = [...options.values()];
  if (items.length > 4) items.splice(3, 1);
  return items;
}

// Se revisan primero las fichas que todavía tienen alguna imagen disponible.
function pendingSlots() {
  const used = new Set(Object.values(picks).map((photo) => photo.identity || photo.id));
  const free = (photo) => !used.has(photo.identity || photo.id);
  return slots.filter((slot) => {
    const pick = picks[slot.id];
    if (pick) return pick.bulk;
    return slot.candidates.some(free) || manual[slot.id]?.some(free);
  });
}

function nextPending() {
  const pending = new Set(pendingSlots());
  const next = slots.findIndex((slot, i) => i > cursor && pending.has(slot));
  return next >= 0 ? next : slots.findIndex((slot) => pending.has(slot));
}

function choose(candidate, slot = slots[cursor]) {
  if (!slot) return;
  if (!available(slot, candidate)) {
    message("review-error", "Esta imagen ya está elegida en otro recuadro.");
    return;
  }
  picks[slot.id] = { ...candidate, bulk: false };
  message("choice-status", "Foto elegida para " + slot.title);
  if (slot.id === slots[cursor]?.id) {
    const next = nextPending();
    if (next >= 0) cursor = next;
  }
  persist();
  render();
  if (slot.id !== slots[cursor]?.id) {
    $("slot-title").focus({ preventScroll: true });
    if ($("slot-title").getBoundingClientRect().top < 80) $("review-dropzone").scrollIntoView();
  }
}

function makeCandidateCard(candidate, idx, picked, isHero, allItems, slot) {
  const chosen = picked?.id === candidate.id;
  const card = document.createElement("div");
  card.className = "candidate" + (isHero ? " hero-choice" : "") + (chosen ? " selected" : "");

  const selectBtn = document.createElement("button");
  selectBtn.type = "button";
  selectBtn.className = "candidate-select";
  selectBtn.setAttribute("aria-pressed", String(chosen));
  selectBtn.setAttribute("aria-label", `Elegir ${candidate.name}`);
  selectBtn.onclick = () => choose(candidate);

  const stage = document.createElement("div");
  stage.className = "candidate-stage";
  const img = document.createElement("img");
  img.alt = "";
  img.src = candidate.url;
  img.loading = isHero ? "eager" : "lazy";
  stage.append(img);

  const info = document.createElement("div");
  info.className = "candidate-info";

  const topMeta = document.createElement("div");
  topMeta.className = "candidate-top-meta";

  const nameEl = document.createElement("span");
  nameEl.className = "candidate-name";
  nameEl.textContent = candidate.name;
  nameEl.title = candidate.name;
  topMeta.append(nameEl);

  const action = element("span", chosen && !picked.bulk ? "Elegida" : "Elegir", "pick-action");
  action.append(icon(chosen && !picked.bulk ? "check" : "arrow"));
  topMeta.append(action);
  info.append(topMeta);

  selectBtn.append(stage, info);

  const tag = document.createElement("span");
  tag.className = "candidate-tag";
  if (idx < 4 && !chosen) {
    const kbd = document.createElement("span");
    kbd.className = "candidate-kbd";
    kbd.textContent = String(idx + 1);
    tag.append(kbd);
  }
  const tagLabel = document.createElement("span");
  if (chosen) {
    if (!picked.bulk) tag.append(icon("check"));
    tagLabel.textContent = picked.bulk ? "Preasignada" : "Confirmada";
  } else if (candidate.manual) tagLabel.textContent = "Foto subida";
  else if (isHero) tagLabel.textContent = "Recomendada";
  else tagLabel.textContent = "";
  if (tagLabel.textContent) tag.append(tagLabel);

  const zoomBtn = document.createElement("button");
  zoomBtn.type = "button";
  zoomBtn.className = "zoom-btn";
  zoomBtn.title = "Ampliar imagen";
  zoomBtn.setAttribute("aria-label", `Ampliar ${candidate.name}`);
  zoomBtn.append(icon("expand"));
  zoomBtn.onclick = (e) => {
    e.stopPropagation();
    openLightbox(candidate.url, candidate.name, { items: allItems, index: idx, slot });
  };

  card.append(selectBtn, tag, zoomBtn);
  return card;
}

let suggesting = false;
let uploading = false;
let exporting = false;

function render(listOnly = false) {
  const slot = slots[cursor];
  if (!slot) return;
  message("slot-index-pill", `Ficha ${cursor + 1} de ${slots.length}`);
  message("slot-title", [slot.title, slot.detail].filter(Boolean).join(" · "));
  message("slot-context", [slot.zone, slot.topic].filter(Boolean).join(" / "));
  message("slot-guidance", slot.guidance);
  $("slot-guidance").hidden = !slot.guidance;
  $("unpick").hidden = !picks[slot.id];

  const complete = Object.keys(picks).length;
  const preassigned = Object.values(picks).filter((pick) => pick.bulk).length;
  const pending = new Set(pendingSlots());
  const confirmed = complete - preassigned;
  const toReview = confirmed + pending.size;
  $("next-pending").disabled = pending.size === 0;
  const pct = toReview ? Math.round((100 * confirmed) / toReview) : 0;
  const count = toReview ? `${confirmed} de ${toReview} fichas con foto revisadas` : "Sin fotos para revisar";
  message("review-count", preassigned ? `${count} · ${preassigned} sin confirmar` : count);
  $("review-ready").hidden = !complete || pending.size > 0;
  $("review-progress").parentElement.hidden = !toReview;
  $("review-pct").hidden = !toReview;
  message("review-pct", `${pct}%`);
  $("review-progress").parentElement.setAttribute("aria-valuenow", String(pct));
  $("review-progress").style.transform = "scaleX(" + pct / 100 + ")";
  $("generate").disabled = !complete || uploading || exporting || suggesting;
  message(
    "generate-label",
    complete ? `Generar PDF · ${complete} ${complete === 1 ? "foto" : "fotos"}` : "Generar PDF",
  );
  $("previous").disabled = cursor === 0;
  $("next").disabled = cursor === slots.length - 1;
  $("auto-accept").disabled = complete === slots.length || suggesting || uploading;
  message("review-error", "");

  const list = $("slot-list");
  const scroll = list.scrollTop;
  list.replaceChildren();
  const q = slotQuery.trim().toLowerCase();
  slots.forEach((s, i) => {
    const isPicked = Boolean(picks[s.id]);
    const hasPhotos = isPicked || pending.has(s);
    if (slotFilter === "pending" && !pending.has(s)) return;
    if (slotFilter === "done" && (!isPicked || picks[s.id].bulk)) return;
    if (slotFilter === "with_candidates" && !hasPhotos) return;
    const hay = `${s.zone} ${s.topic} ${s.title} ${s.detail}`.toLowerCase();
    if (q && !hay.includes(q)) return;

    const button = document.createElement("button");
    button.className = "slot-row" + (i === cursor ? " active" : "") + (isPicked ? " selected" : "");
    button.type = "button";
    button.title = s.detail ? `${s.title} — ${s.detail}` : s.title;
    if (i === cursor) button.setAttribute("aria-current", "true");

    const id = document.createElement("b");
    if (isPicked) {
      id.append(icon("check"));
      button.setAttribute("aria-label", button.title + (picks[s.id].bulk ? ", preasignada" : ", confirmada"));
    } else id.textContent = String(i + 1).padStart(2, "0");

    const textWrap = document.createElement("span");
    textWrap.className = "slot-row-text";
    const title = document.createElement("span");
    title.className = "slot-row-title";
    title.textContent = s.title;
    textWrap.append(title);

    const subText = s.detail || (hasPhotos ? s.topic : `${s.topic ? s.topic + " · " : ""}Sin coincidencias`);
    if (subText) {
      const sub = document.createElement("span");
      sub.className = "slot-row-sub";
      sub.textContent = subText;
      textWrap.append(sub);
    }

    button.append(id, textWrap);
    button.onclick = () => navigate(i);
    list.append(button);
  });
  if (!list.childElementCount) {
    list.append(
      emptyState("No hay fichas con estos filtros.", "Ver todas", () => {
        $("slot-search").value = slotQuery = "";
        document.querySelector('[data-filter="all"]').click();
      }),
    );
  }
  list.scrollTop = scroll;
  if (listOnly) return;
  const active = list.querySelector(".active");
  if (active && list.clientHeight) {
    const delta = active.getBoundingClientRect().top - list.getBoundingClientRect().top;
    if (delta < 0 || delta + active.offsetHeight > list.clientHeight)
      list.scrollTop += delta - (list.clientHeight - active.offsetHeight) / 2;
  }

  const picked = picks[slot.id];
  const items = choicesFor(slot);
  message(
    "choice-title",
    !items.length ? "Sin propuestas" : picked && !picked.bulk ? "Foto elegida" : "Elige una foto",
  );
  $("choice-title").parentElement.querySelector(".choose").hidden = !items.length;
  const grid = $("candidates");
  grid.replaceChildren();
  grid.dataset.count = items.length;

  if (items.length) {
    items.forEach((candidate, idx) =>
      grid.append(makeCandidateCard(candidate, idx, picked, idx === 0 && !candidate.manual, items, slot)),
    );
  } else {
    grid.append(
      emptyState("Puedes añadir una foto de este equipo o dejar la ficha vacía.", "Añadir foto", () =>
        $("manual").click(),
      ),
    );
  }
}

function expandSlots(open) {
  const toggle = $("toggle-slots");
  toggle.setAttribute("aria-expanded", String(open));
  toggle.querySelector("span").textContent = open ? "Ocultar" : "Ver fichas";
}

$("toggle-slots").onclick = () => expandSlots($("toggle-slots").getAttribute("aria-expanded") !== "true");

function navigate(i) {
  cursor = Math.max(0, Math.min(slots.length - 1, i));
  persist();
  render();
  $("slot-title").focus({ preventScroll: true });
  if (matchMedia("(max-width: 1100px)").matches) {
    expandSlots(false);
    $("review-dropzone").scrollIntoView({ block: "nearest" });
  }
}

function renderDoneStats(job) {
  const box = $("done-stats");
  if (!box) return;
  box.replaceChildren();
  const pills = [];
  if (slots.length) pills.push(`${Object.keys(picks).length} de ${slots.length} fichas con foto`);
  pills.push("Word editable (.docx)");
  pills.push(job.pdf_protect ? "PDF con edición restringida" : "PDF estándar");
  message("pdf-label", job.pdf_protect ? "Descargar PDF protegido" : "Descargar PDF");
  for (const text of pills) {
    const span = document.createElement("span");
    span.className = "done-stat-pill";
    span.textContent = text;
    box.append(span);
  }
}

let pollVersion = 0;
async function poll(animate = false) {
  const version = ++pollVersion;
  while (version === pollVersion) {
    let job;
    try {
      job = await api("/api/jobs/" + jobId);
    } catch (error) {
      if (version !== pollVersion) return;
      if (error.status === 404) throw error;
      stopWorkTimer();
      message("connection-message", error.message);
      $("connection-retry").hidden = false;
      $("resume-job").focus();
      return;
    }
    if (version !== pollVersion) return;
    const msg = job.message
      ?.replace(
        /^Decider .*está revisando fotos y descartando las ajenas…$/,
        "Comprobando qué fotos encajan en cada ficha…",
      )
      .replace("Decider está revisando", "Revisando")
      .replace("recuadros…", "fichas…")
      .replace("Extrayendo fichas y preparando la plantilla", "Leyendo las fichas del documento");
    message("job-message", msg);
    if (job.engine_label) message("proc-engine-pill", job.engine_label);
    if (job.telemetry) pushTelemetry(job.telemetry, job.engine);
    if (job.status === "exporting" && $("working").dataset.mode !== "export") workStage("export", [], job.engine);
    updateWorkPhase(job.message || "");
    if (job.status === "error") throw Error(job.message);
    if (!["queued", "running", "review", "exporting", "exported"].includes(job.status)) {
      throw Error("No hemos podido recuperar el estado del informe. Vuelve a abrir DocuForma.");
    }
    if (job.status === "review" || (job.status === "exported" && revisingExport && job.slots)) {
      slots = job.slots;
      cursor = Math.max(0, Math.min(cursor, slots.length - 1));
      if (animate && !job.export_error && job.status === "review") {
        cursor = Math.max(
          0,
          slots.findIndex((slot) => slot.candidates.length),
        );
        persist();
        if (!$("view-workflow").hidden) await finishClassification(job);
        if (version !== pollVersion) return;
      }
      screen("review");
      render();
      message(
        "review-warning",
        job.skipped?.length
          ? `Imágenes omitidas por errores de lectura (${job.skipped.length}): ${job.skipped.join(", ")}`
          : "",
      );
      if (job.export_error) message("review-error", job.export_error);
      return;
    }
    if (job.status === "exported") {
      $("download-word").href = "/api/jobs/" + jobId + "/download/docx";
      $("download-pdf").href = "/api/jobs/" + jobId + "/download/pdf";
      if (job.slots) slots = job.slots;
      $("back-review").hidden = !slots.length;
      $("done-train-box").hidden = !slots.length;
      message("done-message", "Descarga los archivos antes de cerrar el servidor o empezar otro proyecto.");
      renderDoneStats(job);
      screen("done");
      if (job.slots) {
        showLearningResult(job.learning);
        loadTrainingState();
      }
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

async function start(action) {
  if (!$("working").hidden) return;
  message("setup-error", "");
  const doc = $("document").files[0];
  const submitted = action === "convert" ? [] : files;
  if (!doc) {
    message("setup-error", "Elige tu plantilla para continuar.");
    $("setup-error").focus();
    return;
  }
  if (
    submitted.length > 2000 ||
    submitted.some((file) => file.size > 48 * 1024 ** 2) ||
    (doc?.size || 0) > 256 * 1024 ** 2 ||
    submitted.reduce((sum, file) => sum + file.size, doc?.size || 0) >= 1024 ** 3
  ) {
    message(
      "setup-error",
      "Elige hasta 2.000 fotos de 48 MB, un documento de hasta 256 MB y menos de 1 GB en total.",
    );
    $("setup-error").focus();
    return;
  }
  if (action === "convert" && !doc) {
    message("setup-error", "Elige el archivo que quieres convertir.");
    return;
  }
  if (action === "classify" && !files.length && !doc) {
    message("setup-error", "Elige fotos o una plantilla con imágenes.");
    return;
  }
  const form = new FormData();
  if (doc) form.append("document", doc, doc.name);
  form.append("action", action);
  form.append("mode", $("mode").value);
  if (action === "classify") {
    const relPaths = [];
    for (const file of files) {
      form.append("photos", file, file.name);
      relPaths.push(file.webkitRelativePath || file.name);
    }
    form.append("photo_paths", JSON.stringify(relPaths));
  }
  const engineVal = ENGINE_RAM[$("engine").value] ? $("engine").value : DEFAULT_ENGINE;
  if (action === "classify") storage("localStorage", "setItem", "docuforma.engine", engineVal);
  const settings = currentSettings();
  form.append("settings", JSON.stringify(settings));
  resetTelemetry();
  workStage(
    action === "convert" ? "export" : "classify",
    action === "convert" ? [] : [...$("photo-previews").querySelectorAll("img")].map((image) => image.src),
    engineVal,
  );
  message("job-message", "Leyendo archivos…");
  screen("working");
  try {
    const url = action === "classify" && engineVal === "decider_low" ? "/api/jobs/decision-low" : "/api/jobs/decision";
    const response = await api(url, { method: "POST", body: form });
    jobId = response.id;
    revisingExport = false;
    slots = [];
    cursor = 0;
    picks = {};
    manual = {};
    saveJobTraining = $("save-default").checked;
    $("save-job-training").checked = saveJobTraining;
    persist();
    await poll(action === "classify");
  } catch (error) {
    storage("sessionStorage", "removeItem", "docuforma.job");
    screen("setup");
    message("setup-error", error.message);
    $("setup-error").focus();
  }
}

async function uploadManualPhoto(photo) {
  const originalJob = jobId;
  const slot = slots[cursor];
  if (!photo || !originalJob || !slot || uploading || exporting || suggesting) return;
  uploading = true;
  $("manual").disabled = true;
  $("review-dropzone").inert = true;
  message("review-warning", "Añadiendo la foto…");
  const form = new FormData();
  form.append("photo", photo, photo.name);
  try {
    const image = await api("/api/jobs/" + originalJob + "/photos", { method: "POST", body: form });
    if (jobId !== originalJob) return;
    image.manual = true;
    if (!available(slot, image)) throw Error("Esta foto ya está en otra ficha. Elige otra imagen.");
    (manual[slot.id] ??= []).push(image);
    choose(image, slot);
    showToast("Foto elegida para " + slot.title);
  } catch (error) {
    message("review-error", error.message);
  } finally {
    uploading = false;
    $("manual").disabled = false;
    $("review-dropzone").inert = false;
    $("generate").disabled = !Object.keys(picks).length || suggesting;
    $("auto-accept").disabled = Object.keys(picks).length === slots.length || suggesting;
    message("review-warning", "");
    $("slot-title").focus();
  }
}

$("save-job-training").onchange = () => {
  saveJobTraining = $("save-job-training").checked;
  persist();
};

// Horario de aprendizaje compartido por los usuarios de este equipo.
function showSchedule(data) {
  schedule = data;
  $("schedule-form").hidden = !data;
  if (!data) {
    message("schedule-info", "Reinicia el servidor de DocuForma para poder programar el entrenamiento.");
    return;
  }
  if (!scheduleDirty) {
    $("schedule-enabled").checked = data.enabled;
    $("schedule-time").value = data.time;
    message("schedule-error", data.error);
  }
  const next = data.enabled
    ? new Date(data.next_run).toLocaleString("es-ES", {
        weekday: "long",
        day: "numeric",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "";
  message(
    "schedule-info",
    data.enabled
      ? `Próxima comprobación el ${next}. Si DocuForma está cerrado, se hará al volver a abrirlo.`
      : "Horario desactivado. Elige la hora local de este equipo.",
  );
  if (!$("done").hidden && learningResult) showLearningResult(learningResult);
}
$("schedule-form").oninput = (e) => {
  scheduleDirty = true;
  if (e.target === $("schedule-time")) $("schedule-enabled").checked = true;
  message("schedule-info", "Guarda el horario para aplicar el cambio.");
};
$("schedule-form").onsubmit = async (e) => {
  e.preventDefault();
  $("schedule-form").inert = true;
  try {
    const data = await api("/api/training/schedule", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: $("schedule-enabled").checked, time: $("schedule-time").value }),
    });
    scheduleDirty = false;
    showSchedule(data);
    loadTrainingState(false, true);
    showToast(data.enabled ? "Horario guardado" : "Horario desactivado");
  } catch (error) {
    message("schedule-error", error.message);
  } finally {
    $("schedule-form").inert = false;
  }
};

function renderTrainingModels(models, job) {
  const list = $("training-models");
  list.hidden = !models?.length;
  list.replaceChildren();
  if (list.hidden) return;
  const running = job.status === "running";
  const current = running ? Number(job.message?.match(/^(\d+) de 3/)?.[1] || 0) : 0;
  models.forEach((model, i) => {
    const state = running
      ? current === i + 1
        ? "busy"
        : i < current
          ? "done"
          : "waiting"
      : model.active
        ? "done"
        : "waiting";
    const item = element("li", undefined, state);
    item.append(
      icon(state === "done" ? "check" : state === "busy" ? "refresh" : "calendar-clock"),
      model.name,
      element(
        "span",
        state === "done" ? " entrenado" : state === "busy" ? " en curso" : " pendiente",
        "sr-only",
      ),
    );
    list.append(item);
  });
}

async function loadTrainingState(append = false, brief = $("view-training").hidden) {
  clearTimeout(trainingPollTimer);
  datasetRequest?.abort();
  const request = (datasetRequest = new AbortController());
  const offset = append ? trainSamples.length : 0;
  const params = brief
    ? "brief=1"
    : new URLSearchParams({
        offset,
        limit: pageSize,
        filter: datasetFilter,
        q: $("dataset-search").value.trim(),
      });
  if (!brief) {
    $("dataset-grid").setAttribute("aria-busy", "true");
    $("dataset-more-btn").disabled = true;
  }
  if (!brief) message("dataset-subtitle", "Cargando fotos…");
  try {
    const data = await api("/api/training/state?" + params, { signal: request.signal });
    if (request.signal.aborted) return;
    trainingRetries = 0;
    $("training-alert").hidden = true;
    $("save-schedule").disabled = false;
    legacyServer = !data.schedule;
    if (legacyServer) {
      $("save-default").checked = $("save-job-training").checked = saveJobTraining = false;
      $("save-default").closest("label").hidden = $("save-job-training").closest("label").hidden = true;
      $("version-note").hidden = false;
      message(
        "version-message",
        "Servidor anterior. Descarga tus informes y reinicia DocuForma para activar el guardado y el horario.",
      );
    }
    if (!brief) {
      if (!append) catalogItems = data.catalog || [];
      let rows = data.samples || [];
      if (data.total === undefined) {
        // Una instancia anterior puede seguir sirviendo los archivos estáticos nuevos.
        const q = $("dataset-search").value.toLowerCase().trim();
        const matches = {
          all: () => true,
          pending: (item) => !item.trained_in_version && !item.catalog_review,
          trained: (item) => item.trained_in_version,
          review: (item) => item.catalog_review,
          mcp: (item) => item.source === "mcp",
          manual: (item) => item.source !== "mcp",
        };
        rows = rows.filter(
          (item) =>
            matches[datasetFilter](item) &&
            [item.label, item.topic, item.filename, item.detail, item.description]
              .join(" ")
              .toLowerCase()
              .includes(q),
        );
        datasetTotal = rows.length;
        rows = rows.slice(offset, offset + pageSize);
      } else datasetTotal = data.total;
      trainSamples = append ? trainSamples.concat(rows) : rows;
      renderDataset(data.summary.total_samples);
    }
    const s = data.summary || {};
    const m = s.model || {};

    if (!scheduleDirty) showSchedule(data.schedule);
    message("tr-stat-samples", String(s.total_samples || 0));
    message("tr-stat-classes", String(s.unique_labels || 0));
    const pending = s.pending_samples || 0;
    message("tr-stat-pending", String(pending));
    updatePendingBadge(pending);
    syncEngine();

    if (!brief && !append) {
      const dl = $("catalog-datalist");
      dl.replaceChildren();
      const seenLabels = new Set();
      for (const item of catalogItems) {
        if (seenLabels.has(item.label)) continue;
        seenLabels.add(item.label);
        const opt = document.createElement("option");
        opt.value = item.label;
        opt.label = `${item.topic} · ${item.zone}`;
        dl.append(opt);
      }
    }

    const job = data.job || {};
    const isRunning = job.status === "running";
    renderTrainingModels(s.models, job);
    const libraryVersion = [s.total_samples, s.pending_samples, s.review_samples, m.version].join("/");
    if (
      brief &&
      !isRunning &&
      !$("view-training").hidden &&
      ($("btn-process-training").classList.contains("busy") ||
        $("dataset-grid").dataset.version !== libraryVersion)
    ) {
      return loadTrainingState(false, false);
    }
    if (!brief) $("dataset-grid").dataset.version = libraryVersion;
    $("btn-process-training").disabled = isRunning || !s.unique_labels;
    const initialDeciders = m.active && !s.training_complete && s.models?.length && pending > 0;
    const status = isRunning
      ? job.message || "Entrenando con las fotos guardadas…"
      : job.status === "error"
        ? job.message
        : initialDeciders
          ? "El próximo entrenamiento incluirá toda la biblioteca para completar los tres modelos."
          : s.review_samples === 1
            ? "Hay una foto por revisar."
            : s.review_samples
              ? `${s.review_samples} fotos necesitan revisión.`
              : pending
                ? "Hay fotos nuevas para el próximo entrenamiento."
                : s.total_samples
                  ? "Todas las fotos están al día."
                  : "Las fotos que confirmes aparecerán aquí.";
    message("tr-job-status", status);
    $("tr-job-status").classList.toggle("error", job.status === "error");
    $("try-example").disabled = isRunning;
    const last = s.history?.at(-1);
    const date = new Date(last?.trained_at);
    $("trained-date").hidden = !m.active || Number.isNaN(date.getTime());
    if (!$("trained-date").hidden) {
      const when = date.toLocaleString("es-ES", { dateStyle: "medium", timeStyle: "short" });
      message(
        "trained-date",
        "Último entrenamiento" + (last.source === "scheduled" ? " automático" : "") + " · " + when,
      );
    }
    $("btn-process-training").classList.toggle("busy", isRunning);
    clearTimeout(trainingPollTimer);
    if (isRunning || (data.schedule?.enabled && !$("view-training").hidden)) {
      trainingPollTimer = setTimeout(
        () => {
          trainingPollTimer = null;
          loadTrainingState(false, true);
        },
        isRunning ? 1500 : 15000,
      );
    }
  } catch (err) {
    if (request.signal.aborted) return;
    $("training-alert").hidden = false;
    $("btn-process-training").disabled = true;
    $("save-schedule").disabled = true;
    $("try-example").disabled = true;
    message("dataset-subtitle", trainSamples.length ? "Últimas fotos cargadas" : "Biblioteca sin actualizar");
    if (err.offline || err.status >= 500) {
      message(
        "training-error",
        "Se ha perdido la conexión con DocuForma. Volveremos a intentarlo automáticamente.",
      );
      const delay = Math.min(30000, 2000 * 2 ** trainingRetries++);
      trainingPollTimer = setTimeout(() => loadTrainingState(append && !$("view-training").hidden), delay);
    } else {
      message("training-error", err.message);
    }
  } finally {
    if (!request.signal.aborted) {
      $("dataset-grid").removeAttribute("aria-busy");
      $("dataset-more-btn").disabled = false;
    }
  }
}

$("training-retry").onclick = () => loadTrainingState();

function renderDataset(total) {
  const grid = $("dataset-grid");
  grid.replaceChildren();
  const visible = trainSamples;
  message(
    "dataset-subtitle",
    !total
      ? "Todavía no hay fotos"
      : datasetTotal === total && visible.length === total
        ? total === 1
          ? "1 foto"
          : total + " fotos"
        : `${visible.length} de ${datasetTotal} resultados`,
  );
  $("dataset-more-wrap").hidden = datasetTotal <= visible.length;
  message("dataset-more-btn", "Mostrar más fotos (" + (datasetTotal - visible.length) + " restantes)");
  if (!visible.length) {
    grid.append(
      emptyState(
        total ? "No hay fotos con estos filtros." : "Elige fotos y añade su etiqueta para empezar.",
        total ? "Quitar filtros" : "Elegir fotos",
        () => {
          if (!total) return $("examples").showModal();
          $("dataset-search").value = "";
          document.querySelector('[data-ds-filter="all"]').click();
        },
      ),
    );
    return;
  }

  for (const s of visible) {
    const card = document.createElement("article");
    card.className = "sample-card";
    const img = document.createElement("img");
    img.src = s.preview_url;
    img.alt = s.label;
    img.loading = "lazy";
    const preview = element("button", undefined, "sample-preview");
    preview.type = "button";
    preview.setAttribute("aria-label", "Ampliar " + s.label);
    preview.append(img);
    preview.onclick = () => openLightbox(s.preview_url, `${s.label} — ${s.filename}`);
    img.style.cursor = "zoom-in";

    const body = document.createElement("div");
    body.className = "sample-body";
    const lbl = document.createElement("div");
    lbl.className = "sample-label";
    lbl.textContent = s.label;

    const meta = document.createElement("div");
    meta.className = "sample-meta";
    const statePill = document.createElement("span");
    statePill.className = "pill-mini" + (s.trained_in_version ? "" : " pending");
    statePill.textContent = s.catalog_review
      ? "Revisar etiqueta"
      : s.trained_in_version
        ? "Aprendida"
        : "Pendiente";
    if (s.catalog_review) statePill.title = s.catalog_review;
    meta.append(statePill);

    body.append(lbl, meta);
    const foot = document.createElement("div");
    foot.className = "sample-actions";
    const fn = document.createElement("span");
    fn.textContent = s.filename;
    fn.title = s.filename;
    fn.style.overflow = "hidden";
    fn.style.textOverflow = "ellipsis";
    fn.style.whiteSpace = "nowrap";
    const del = document.createElement("button");
    del.type = "button";
    del.className = "text-btn small-btn";
    del.style.color = "var(--danger)";
    del.append(icon("trash"));
    del.setAttribute("aria-label", "Eliminar " + s.label);
    del.title = "Eliminar muestra";
    del.onclick = async () => {
      if (!confirm("¿Eliminar «" + s.filename + "» de las fotos de entrenamiento? No se puede deshacer."))
        return;
      del.disabled = true;
      try {
        await api("/api/training/samples/" + s.id, { method: "DELETE" });
        showToast("Muestra eliminada.");
        loadTrainingState();
      } catch (err) {
        del.disabled = false;
        showToast(err.message);
      }
    };
    foot.append(fn);
    if (s.catalog_review) {
      const relabel = document.createElement("button");
      relabel.type = "button";
      relabel.className = "text-btn small-btn";
      relabel.textContent = "Cambiar ficha";
      relabel.onclick = () => openSampleRelabel(s);
      foot.append(relabel);
    }
    foot.append(del);
    card.append(preview, body, foot);
    grid.append(card);
  }
}

function openSampleRelabel(sample) {
  const dialog = document.createElement("dialog");
  dialog.setAttribute("aria-label", "Cambiar ficha");
  const form = document.createElement("form");
  form.className = "form-stack";
  const field = document.createElement("label");
  field.textContent = "Ficha de la foto";
  const select = document.createElement("select");
  select.required = true;
  select.add(new Option("Selecciona una ficha", ""));
  const classes = new Map(catalogItems.map((item) => [item.label, item]));
  for (const item of classes.values()) select.add(new Option(item.label, item.label));
  field.append(select);
  const save = document.createElement("button");
  save.className = "primary";
  save.type = "submit";
  save.textContent = "Guardar ficha";
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "outline";
  cancel.textContent = "Cancelar";
  cancel.onclick = () => dialog.close();
  const errorNote = element("p", "", "error");
  errorNote.setAttribute("role", "alert");
  form.append(field, errorNote, save, cancel);
  form.onsubmit = async (event) => {
    event.preventDefault();
    const item = classes.get(select.value);
    if (!item) return;
    save.disabled = true;
    try {
      await api("/api/training/samples/" + sample.id, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          label: item.label,
          zone: item.zone,
          topic: item.topic,
          detail: item.detail,
          description: item.guidance,
        }),
      });
      dialog.close();
      loadTrainingState();
    } catch (error) {
      errorNote.textContent = error.message;
      save.disabled = false;
    }
  };
  dialog.append(form);
  dialog.addEventListener("close", () => dialog.remove(), { once: true });
  document.body.append(dialog);
  dialog.showModal();
}

function updateTrainFilesPreview(selected) {
  trainFiles = selected.filter((f) => IMAGE_RE.test(f.name));
  message(
    "train-files-info",
    trainFiles.length
      ? trainFiles.length === 1
        ? "1 foto seleccionada"
        : `${trainFiles.length} fotos seleccionadas`
      : "Arrastra fotos o selecciona una carpeta",
  );
  const strip = $("train-preview-strip");
  strip.replaceChildren();
  trainFiles.slice(0, 12).forEach((file) => {
    const img = document.createElement("img");
    img.src = URL.createObjectURL(file);
    img.alt = file.name;
    img.onload = img.onerror = () => URL.revokeObjectURL(img.src);
    strip.append(img);
  });
}

let mcpVersion = 0;
async function loadMcpStatus() {
  const version = ++mcpVersion;
  $("btn-mcp-toggle").disabled = true;
  message("mcp-error", "");
  try {
    const data = await api("/api/mcp/status");
    if (version !== mcpVersion) return;
    mcpData = data;
    message("mcp-url", data.http_url);
    $("btn-mcp-toggle").disabled = false;
    const btn = $("btn-mcp-toggle");
    btn.setAttribute("aria-pressed", String(mcpData.enabled));
    message("mcp-toggle-label", mcpData.enabled ? "MCP Activo" : "MCP Pausado");
    $("mcp-config-http").textContent = JSON.stringify(mcpData.configs.http, null, 2);
    $("mcp-config-stdio").textContent = JSON.stringify(mcpData.configs.stdio, null, 2);

    const toolCount = (mcpData.tools || []).length;
    message("mcp-tools-summary", `Ver las ${toolCount} herramientas MCP disponibles`);
    const ul = $("mcp-tools-list");
    ul.replaceChildren();
    for (const tool of mcpData.tools || []) {
      const li = document.createElement("li");
      li.append(element("code", tool.name), " — " + tool.description);
      ul.append(li);
    }

    const logsBox = $("mcp-logs");
    logsBox.replaceChildren();
    if (!mcpData.logs?.length) {
      const p = document.createElement("p");
      p.className = "muted-small";
      p.textContent = "Aún no ha habido llamadas MCP. Conecta tu LLM usando la configuración de arriba.";
      logsBox.append(p);
    } else {
      for (const row of mcpData.logs) {
        const div = document.createElement("div");
        div.className = "mcp-log-row" + (row.ok ? "" : " err");
        const text = element("span");
        text.append(element("strong", row.tool), " · " + row.summary);
        const date = new Date(row.at);
        div.append(text, element("time", isNaN(date) ? "" : date.toLocaleString("es-ES")));
        logsBox.append(div);
      }
    }
  } catch (err) {
    if (version === mcpVersion) message("mcp-error", err.message + " Pulsa Actualizar.");
  }
}

async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(`${label} copiado al portapapeles.`);
  } catch {
    showToast("No se pudo copiar automáticamente.");
  }
}

// Solo se crean URL locales para las miniaturas visibles.
function renderPhotoSelection() {
  const previews = $("photo-previews");
  for (const image of previews.querySelectorAll("img")) URL.revokeObjectURL(image.src);
  previews.replaceChildren();
  previews.hidden = !files.length;
  for (const file of files.slice(0, 3)) {
    const image = element("img");
    image.alt = "";
    image.onerror = () => {
      URL.revokeObjectURL(image.src);
      image.replaceWith(icon("images"));
    };
    image.src = URL.createObjectURL(file);
    previews.append(image);
  }
  const count = files.length;
  const title = count === 1 ? "1 foto seleccionada" : `${count} fotos seleccionadas`;
  const size = files.reduce((total, file) => total + file.size, 0);
  const mb = (size / 1024 ** 2).toLocaleString("es-ES", { maximumFractionDigits: 1 });
  message("photo-info", count ? title : "Arrastra tus fotos aquí");
  message(
    "photo-detail",
    count
        ? (count === 1 ? files[0].name : "Selección actual") + " · " + (mb === "0" ? "< 0,1" : mb) + " MB"
        : "JPG, PNG, WebP y más · Hasta 2.000 fotos",
  );
  $("clear-photos").hidden = !count;
  refreshSetup();
}

function refreshSetup() {
  const doc = $("document").files[0];
  const hasPhotos = files.length > 0;
  const ready = Boolean(doc);
  message("doc-info", doc ? "Plantilla elegida" : "Elige una plantilla para continuar");
  $("clear-doc").hidden = !doc;
  message("summary-doc", doc?.name || "Sin plantilla");
  $("summary-doc").title = doc?.name || "Elige una plantilla";
  message(
    "summary-photos",
    files.length
        ? files.length + (files.length === 1 ? " foto" : " fotos")
        : doc
          ? "Del documento"
          : "",
  );
  message(
    "setup-next",
    hasPhotos && doc
      ? "Todo listo para iniciar la clasificación."
      : doc
        ? "Se buscarán imágenes en el documento."
        : "Elige una plantilla para empezar.",
  );
  $("start").disabled = !ready;
  message("setup-error", "");
  $("conversion-options").hidden = !doc;
  $("doc-dropzone").classList.toggle("is-ready", Boolean(doc));
  $("photo-dropzone").classList.toggle("is-ready", hasPhotos);
}

// ==================== EVENTOS ====================
$("nav-workflow").onclick = () => setView("workflow");
$("nav-training").onclick = () => setView("training");
$("open-settings").onclick = () => $("settings").showModal();
if ($("summary-open-settings")) {
  $("summary-open-settings").onclick = () => $("settings").showModal();
}

$("document").onchange = refreshSetup;
$("clear-doc").onclick = () => {
  $("document").value = "";
  $("mode").value = "auto";
  refreshSetup();
  $("document").focus({ preventScroll: true });
};

function selectPhotos(incoming) {
  const selected = [...incoming].filter((file) => IMAGE_RE.test(file.name));
  if (!selected.length) {
    showToast("No hay imágenes compatibles. Prueba con archivos JPEG o PNG.");
    return;
  }
  files = selected;

  renderPhotoSelection();
}

for (const id of ["photos", "photo-files"]) {
  $(id).onchange = (event) => {
    selectPhotos(event.target.files);
    event.target.value = "";
  };
}
$("photo-dropzone").onclick = (event) => {
  if (!event.target.closest("label, button, input")) $("photo-files").click();
};
$("clear-photos").onclick = () => {
  files = [];

  renderPhotoSelection();
  $("photo-files").focus({ preventScroll: true });
};

bindDropzone($("doc-dropzone"), (dropped) => {
  const doc = dropped.find((f) => DOCUMENT_RE.test(f.name) || IMAGE_RE.test(f.name));
  if (!doc) {
    showToast("Suelta un documento o una imagen compatible.");
    return;
  }
  const dt = new DataTransfer();
  dt.items.add(doc);
  $("document").files = dt.files;
  $("document").onchange();
});

bindDropzone($("photo-dropzone"), selectPhotos);

bindDropzone($("review-dropzone"), (dropped) => {
  const img = dropped.find((f) => IMAGE_RE.test(f.name));
  if (img && !$("review").hidden) uploadManualPhoto(img);
});

$("start").onclick = () => start("classify");
$("only-convert").onclick = () => start("convert");
$("previous").onclick = () => navigate(cursor - 1);
$("next").onclick = () => navigate(cursor + 1);

$("slot-search").oninput = () => {
  slotQuery = $("slot-search").value;
  render(true);
};
document.querySelectorAll("[data-filter]").forEach((btn) => {
  btn.onclick = () => {
    slotFilter = btn.dataset.filter;
    document.querySelectorAll("[data-filter]").forEach((b) => b.classList.toggle("active", b === btn));
    render(true);
  };
});

$("next-pending").onclick = () => {
  const next = nextPending();
  if (next >= 0) navigate(next);
};
$("unpick").onclick = () => {
  const slot = slots[cursor];
  const pick = picks[slot.id];
  if (!pick) return;
  if (
    !pick.bulk &&
    !confirm(
      "¿Quitar esta foto del informe? Si ya se guardó para entrenar, seguirá en tus fotos de entrenamiento.",
    )
  )
    return;
  delete picks[slot.id];
  persist();
  render();
  $("slot-title").focus();
};
$("auto-accept").onclick = async () => {
  if (suggesting || exporting || uploading) return;
  suggesting = true;
  $("generate").disabled = true;
  const button = $("auto-accept");
  const originalJob = jobId;
  const previous = picks;
  const selection = Object.fromEntries(Object.entries(picks).map(([id, item]) => [id, item.id]));
  button.disabled = true;
  try {
    const data = await api("/api/jobs/" + originalJob + "/suggest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ selection }),
    });
    if (jobId !== originalJob || picks !== previous) return;
    if (
      JSON.stringify(selection) !==
      JSON.stringify(Object.fromEntries(Object.entries(picks).map(([id, item]) => [id, item.id])))
    )
      return;
    const suggestions = Object.entries(data.picks);
    for (const [id, photo] of suggestions) picks[id] = { ...photo, bulk: true };
    if (suggestions.length && !picks[slots[cursor].id]?.bulk) cursor = Math.max(0, nextPending());
    persist();
    render();
    showToast(
      suggestions.length
        ? `${suggestions.length} recuadros preasignados para revisar.`
        : "No quedan fotos disponibles para preasignar.",
    );
  } catch (error) {
    message("review-error", error.message);
  } finally {
    suggesting = false;
    button.disabled = Object.keys(picks).length === slots.length || uploading;
    $("generate").disabled = !Object.keys(picks).length || uploading;
  }
};

$("manual").onchange = async () => {
  const photo = $("manual").files[0];
  $("manual").value = "";
  await uploadManualPhoto(photo);
};

$("generate").onclick = async () => {
  if (exporting || uploading || suggesting) return;
  exporting = true;
  workStage(
    "export",
    Object.values(picks)
      .slice(0, 3)
      .map((photo) => photo.url),
  );
  screen("working");
  message("job-message", "Preparando la selección…");
  message("review-error", "");
  const selection = Object.fromEntries(Object.entries(picks).map(([id, item]) => [id, item.id]));
  $("generate").disabled = true;
  try {
    await api("/api/jobs/" + jobId + "/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(legacyServer ? { selection } : { selection, confirmed: confirmedPhotos() }),
    });
    revisingExport = false;
    persist();
    message("job-message", "Generando Word y PDF…");
    updateWorkPhase("Generando");
    await poll();
  } catch (error) {
    exporting = false;
    screen("review");
    render();
    message("review-error", error.message);
  } finally {
    exporting = false;
    $("generate").disabled = !Object.keys(picks).length;
  }
};

$("back-review").onclick = () => {
  revisingExport = true;
  persist();
  screen("review");
  render();
};
$("open-training-from-done").onclick = () => setView("training");

$("add-examples").onclick = () => $("examples").showModal();
$("try-example").onclick = () => $("tester").showModal();
for (const button of document.querySelectorAll("[data-close]"))
  button.onclick = () => button.closest("dialog").close();

// Entrenamiento eventos
$("train-files").onchange = () => updateTrainFilesPreview([...$("train-files").files]);
$("train-folder").onchange = () => updateTrainFilesPreview([...$("train-folder").files]);
bindDropzone($("train-dropzone"), (dropped) => updateTrainFilesPreview(dropped));

$("train-label").onchange = () => {
  const val = $("train-label").value.trim();
  const hit = catalogItems.find((c) => c.label.toLowerCase() === val.toLowerCase());
  if (hit) {
    $("train-topic").value = hit.topic;
    $("train-detail").value = hit.detail;
  }
};

$("sample-form").onsubmit = async (event) => {
  event.preventDefault();
  if ($("btn-add-samples").disabled) return;
  message("train-form-error", "");
  message("train-form-ok", "");
  const label = $("train-label").value.trim();
  if (!trainFiles.length) {
    message("train-form-error", "Selecciona al menos una foto.");
    $("train-files").focus();
    return;
  }
  if (!label) {
    message("train-form-error", "Indica qué es la foto (etiqueta o ficha).");
    return;
  }

  const form = new FormData();
  form.append("label", label);
  form.append("topic", $("train-topic").value.trim());
  form.append("detail", $("train-detail").value.trim());
  form.append("description", $("train-description").value.trim());
  for (const f of trainFiles) form.append("photos", f, f.name);

  $("btn-add-samples").disabled = true;
  $("train-dropzone").inert = true;
  $("sample-form").inert = true;
  message("train-form-ok", "Guardando fotos…");
  try {
    const res = await api("/api/training/samples", { method: "POST", body: form });
    message("train-form-ok", "");
    $("examples").close();
    showToast(res.count === 1 ? "Foto guardada" : res.count + " fotos guardadas");
    trainFiles = [];
    $("train-files").value = "";
    $("train-folder").value = "";
    updateTrainFilesPreview([]);
    $("sample-form").reset();
    loadTrainingState();
  } catch (err) {
    message("train-form-ok", "");
    message("train-form-error", err.message);
  } finally {
    $("btn-add-samples").disabled = false;
    $("train-dropzone").inert = $("sample-form").inert = false;
  }
};

$("btn-process-training").onclick = async () => {
  const multi = !$("training-models").hidden;
  const prompt = multi
    ? "¿Entrenar Mistral, Decider XHigh y Decider Low con las fotos guardadas? Se actualizarán juntos al terminar. La primera vez puede tardar bastante."
    : "¿Entrenar Mistral con las fotos guardadas?";
  if (!confirm(prompt)) return;
  $("btn-process-training").disabled = true;
  try {
    await api("/api/training/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    showToast("Entrenamiento iniciado");
    loadTrainingState();
  } catch (err) {
    showToast(err.message);
    loadTrainingState();
  }
};

$("dataset-search").oninput = () => {
  datasetRequest?.abort();
  clearTimeout(trainingPollTimer);
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadTrainingState(), 240);
};
document.querySelectorAll("[data-ds-filter]").forEach((btn) => {
  btn.onclick = () => {
    clearTimeout(searchTimer);
    datasetFilter = btn.dataset.dsFilter;
    document.querySelectorAll("[data-ds-filter]").forEach((b) => b.classList.toggle("active", b === btn));
    loadTrainingState();
  };
});
$("dataset-more-btn").onclick = () => loadTrainingState(true);

$("test-photo-input").onchange = async () => {
  const file = $("test-photo-input").files[0];
  $("test-photo-input").value = "";
  if (!file) return;
  $("test-photo-input").disabled = true;
  $("test-results").hidden = true;
  message("test-photo-status", "Clasificando la imagen…");
  const form = new FormData();
  form.append("photo", file, file.name);
  try {
    const res = await api("/api/training/test", { method: "POST", body: form });
    message("test-photo-status", "Etiquetas más probables");
    const box = $("test-results");
    box.replaceChildren();
    box.hidden = false;
    const preds = res.top_predictions || [];
    for (const p of preds.slice(0, 4)) {
      const row = element("div", undefined, "test-row");
      row.append(element("strong", p.rank + ". " + [p.title, p.detail].filter(Boolean).join(" · ")));
      box.append(row);
    }
  } catch (err) {
    message("test-photo-status", err.message);
  } finally {
    $("test-photo-input").disabled = false;
  }
};

// MCP eventos
$("btn-mcp-toggle").onclick = async () => {
  if (!mcpData) return;
  $("btn-mcp-toggle").disabled = true;
  try {
    const res = await api("/api/mcp/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: !mcpData.enabled }),
    });
    showToast(res.enabled ? "Servidor MCP encendido en /mcp." : "Servidor MCP pausado.");
    loadMcpStatus();
  } catch (err) {
    $("btn-mcp-toggle").disabled = false;
    showToast(err.message);
  }
};

const tabs = [...document.querySelectorAll("[data-mcp-tab]")];
tabs.forEach((tab, index) => {
  const key = tab.dataset.mcpTab;
  const panel = $("mcp-panel-" + key);
  tab.id = "tab-" + key;
  tab.setAttribute("role", "tab");
  tab.setAttribute("aria-controls", panel.id);
  panel.setAttribute("role", "tabpanel");
  panel.setAttribute("aria-labelledby", tab.id);
  tab.onclick = () => {
    for (const other of tabs) {
      other.classList.toggle("active", other === tab);
      other.setAttribute("aria-selected", String(other === tab));
      other.tabIndex = other === tab ? 0 : -1;
      $("mcp-panel-" + other.dataset.mcpTab).hidden = other !== tab;
    }
  };
  tab.onkeydown = (event) => {
    const next = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const target = tabs[(next + tabs.length) % tabs.length];
    target.click();
    target.focus();
  };
});
tabs[0].click();
for (const group of document.querySelectorAll(".filter-pills")) {
  const buttons = group.querySelectorAll("button");
  buttons.forEach((button) => {
    button.setAttribute("aria-pressed", String(button.classList.contains("active")));
    button.addEventListener("click", () =>
      buttons.forEach((other) => other.setAttribute("aria-pressed", String(other === button))),
    );
  });
}
$("btn-copy-mcp-url").onclick = () => copyText(mcpData?.http_url || location.origin + "/mcp", "URL MCP");
$("btn-copy-http-cfg").onclick = () => copyText($("mcp-config-http").textContent, "JSON HTTP MCP");
$("btn-copy-stdio-cfg").onclick = () => copyText($("mcp-config-stdio").textContent, "JSON Stdio MCP");
$("btn-copy-prompt").onclick = () => copyText($("mcp-prompt-example").textContent, "Instrucción para el LLM");
$("btn-refresh-mcp").onclick = loadMcpStatus;

// Atajos de teclado (Revisión + Lightbox)
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || uploading || exporting) return;
  if ($("lightbox").open) {
    if (lightboxState?.slot) {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        $("lightbox-prev").click();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        $("lightbox-next").click();
      } else if (e.key === "Enter" && document.activeElement.tagName !== "BUTTON") {
        e.preventDefault();
        $("lightbox-choose").click();
      }
    }
    return;
  }
  if ($("review").hidden || $("view-workflow").hidden) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
  if (document.querySelector("dialog[open]")) return;
  if (e.key === "ArrowLeft" && cursor > 0) {
    e.preventDefault();
    navigate(cursor - 1);
  } else if (e.key === "ArrowRight" && cursor < slots.length - 1) {
    e.preventDefault();
    navigate(cursor + 1);
  } else if (["1", "2", "3", "4"].includes(e.key)) {
    const button = $("candidates").querySelectorAll(".candidate-select")[Number(e.key) - 1];
    if (button) {
      e.preventDefault();
      button.click();
    }
  }
});

for (const link of document.querySelectorAll("[data-new-project]")) {
  link.onclick = async (event) => {
    if (link.hasAttribute("data-discard") && jobId && $("version-note").hidden) {
      event.preventDefault();
      if (
        !confirm(
          "¿Empezar otro proyecto? Se borrarán las copias temporales de este informe en todas las pestañas. Descarga primero el Word y el PDF. Las fotos de entrenamiento se conservan.",
        )
      )
        return;
      try {
        await api("/api/jobs/" + jobId, { method: "DELETE" });
      } catch (error) {
        if (error.status !== 404) {
          showToast(error.message);
          return;
        }
      }
      storage("sessionStorage", "removeItem", "docuforma.job");
      location.assign("/");
      return;
    }
    if (
      (jobId || files.length || $("document").files.length || trainFiles.length) &&
      !confirm(
        "¿Empezar otro proyecto? Se perderá la selección actual. Descarga primero los documentos que quieras conservar.",
      )
    ) {
      event.preventDefault();
      return;
    }
    storage("sessionStorage", "removeItem", "docuforma.job");
  };
}

function syncEngine() {
  const selector = $("engine");
  if (!selector || !selector.selectedOptions.length) return;
  message("engine-name", selector.selectedOptions[0].textContent.split(" · máx.")[0]);
  updateSummaryConfig();
}
$("exit-preview").onclick = () => {
  stopPreviewMode();
  if (location.hash === "#preview-working") {
    window.history.replaceState(null, "", location.pathname);
  }
  screen("setup");
};
window.addEventListener("hashchange", () => {
  if (location.hash === "#preview-working") startPreviewWorking();
  else if ($("working").classList.contains("is-preview")) {
    stopPreviewMode();
    screen("setup");
  }
});
async function resume() {
  resetTelemetry();
  workStage("classify");
  screen("working");
  try {
    await poll();
  } catch (error) {
    storage("sessionStorage", "removeItem", "docuforma.job");
    jobId = "";
    screen("setup");
    message("setup-error", error.message);
  }
}
$("resume-job").onclick = resume;
window.addEventListener("pagehide", () => {
  pollVersion++;
  datasetRequest?.abort();
  stopWorkTimer();
  stopPreviewMode();
  [searchTimer, trainingPollTimer, toastTimer].forEach(clearTimeout);
});
window.addEventListener("pageshow", (event) => {
  if (!event.persisted) return;
  loadTrainingState();
  if (!$("working").hidden && jobId) resume();
});

// Arranque
initTheme();
initSettings();
refreshSetup();
loadTrainingState();

if (location.hash === "#preview-working") {
  startPreviewWorking();
} else {
  try {
    const saved = JSON.parse(storage("sessionStorage", "getItem", "docuforma.job") || "null");
    if (saved) {
      ({ jobId, cursor, picks, manual } = saved);
      revisingExport = saved.revisingExport === true;
      saveJobTraining = saved.saveJobTraining === true;
      $("save-job-training").checked = saveJobTraining;
      if (!/^[a-f0-9]{32}$/.test(jobId)) throw Error();
      resume();
    }
  } catch {
    storage("sessionStorage", "removeItem", "docuforma.job");
    showToast("No pudimos recuperar el proyecto anterior.");
  }
}
