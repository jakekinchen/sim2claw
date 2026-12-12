const byId = (id) => document.getElementById(id);
const inputSelect = byId("input");
const runButton = byId("run");
const runStatus = byId("run-status");
const connection = byId("connection");
const retryButton = byId("retry");
const viewport = byId("viewport");
const stageNote = byId("stage-note");
const simulationPosition = byId("position");
const playButton = byId("play");
const endButton = byId("end");
const resetView = byId("reset-view");
const video = byId("camera");
const cameraPosition = byId("camera-position");
const cameraPlay = byId("camera-play");
const jointSelect = byId("joint");

let workcell;
let currentInput;
let viewer;
let inputVersion = 0;
let runs = [];
let selectedRun;
let runListVersion = 0;
let loadingRuns = false;
let running = false;
let telemetry;
let chartScale;

const clock = new Intl.NumberFormat("en", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

const runDate = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
});

const cameraView = {
  position: [0.56, 1.02, 1.47],
  target: [-0.133, 0.55, 0.87],
  fov_degrees: 34,
};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Time unavailable" : runDate.format(date);
}

function formatValue(value, unit = "") {
  if (value === undefined || value === null) return "Unavailable";
  if (typeof value === "number") {
    return `${Number(value.toFixed(2))}${unit ? ` ${unit}` : ""}`;
  }
  return String(value);
}

async function api(path, data) {
  const request = { cache: "no-store" };
  if (data) {
    request.method = "POST";
    request.headers = { "Content-Type": "application/json" };
    request.body = JSON.stringify(data);
  }
  const response = await fetch(`/api/v1/${path}`, request);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Harness returned HTTP ${response.status}.`);
  return result;
}

function setRunStatus(message, state = "") {
  runStatus.textContent = message;
  runStatus.dataset.state = state;
}

function renderStreams(streams) {
  const rows = streams.map((stream) => {
    const ready = stream.state === "ready";
    const row = element("li");
    const name = element("span", stream.title, "stream-name");
    const status = element("span", ready ? "Available" : "Unavailable", "stream-state");
    status.dataset.state = ready ? "online" : "offline";
    row.append(name, status);
    if (stream.detail) row.append(element("span", stream.detail, "stream-detail"));
    return row;
  });
  byId("streams").replaceChildren(...rows);
}

function setSimulationControls(enabled) {
  [simulationPosition, playButton, endButton, resetView].forEach((control) => {
    control.disabled = !enabled;
  });
}

function setSimulationTime({ current, duration, fraction }) {
  simulationPosition.value = Math.round(fraction * Number(simulationPosition.max));
  const message = `${clock.format(current)} s / ${clock.format(duration)} s`;
  byId("simulation-time").textContent = message;
  simulationPosition.setAttribute("aria-valuetext", message);
}

function seekSimulation(fraction) {
  viewer.pause();
  viewer.setFraction(fraction);
}

async function loadSimulation(input, version) {
  viewer?.pause();
  viewport.dataset.state = "loading";
  stageNote.textContent = "Loading simulation…";
  setSimulationTime({ current: 0, duration: 0, fraction: 0 });
  setSimulationControls(false);
  if (!viewer) {
    try {
      const { ThreeReplayViewer } = await import("./studio3d.js");
      if (version !== inputVersion) return;
      viewer = new ThreeReplayViewer({ canvas: byId("replay"), cameraView });
      viewer.onTime = setSimulationTime;
      viewer.onPlayState = (playing) => {
        playButton.textContent = playing ? "Pause" : "Play";
      };
    } catch (error) {
      if (version !== inputVersion) return;
      viewport.dataset.state = "unavailable";
      stageNote.textContent = "Interactive 3D is unavailable. Showing a workcell still.";
      console.warn("Could not start WebGL", error);
      return;
    }
  }
  try {
    await viewer.load(input.inspection);
    if (version !== inputVersion) return;
    viewer.setFraction(0);
    viewport.dataset.state = "ready";
    stageNote.textContent = "Drag to orbit · scroll to zoom";
    setSimulationControls(true);
  } catch (error) {
    if (version !== inputVersion) return;
    viewport.dataset.state = "unavailable";
    stageNote.textContent = "The saved simulation could not be loaded.";
    console.warn("Could not load simulation", error);
  }
}

function showEvaluation(run) {
  byId("evaluation").hidden = !run;
  if (!run) return;
  const input = workcell.inputs.find((item) => item.id === run.input_id);
  byId("evaluated-input").textContent = input?.title || run.input_id;
  const { checks = [], result } = run.evaluation;
  const verdict = byId("verdict");
  verdict.hidden = !result;
  if (result) {
    verdict.dataset.state = result.passed ? "pass" : "fail";
    verdict.textContent = result.passed ? "Simulation passed" : "Simulation criteria unmet";
  }

  const items = [];
  if (result) {
    items.push(
      fact("Peak pawn lift", formatValue(result.peak_lift_mm, "mm")),
      fact("Target distance", formatValue(result.final_distance_mm, "mm")),
      fact("Other-piece movement", formatValue(result.collateral_displacement_mm, "mm")),
    );
  }
  const published = byId("published");
  published.replaceChildren();
  if (items.length) {
    published.append(evaluationGroup("Published simulation result", items));
  }

  const audit = byId("checks");
  audit.replaceChildren();
  if (checks.length) {
    audit.append(evaluationGroup(
      "Run audit",
      checks.map((check) => fact(
        check.label,
        formatValue(check.value, check.unit),
        check.passed ? "Passed" : "Failed",
        check.description,
      )),
    ));
  }
  byId("receipt-id").textContent = run.id;
  byId("receipt-date").textContent = formatDate(run.created_at);
  byId("receipt-json").textContent = JSON.stringify(run, null, 2);
}

function evaluationGroup(title, rows) {
  const section = element("section", undefined, "evaluation-group");
  const list = element("dl", undefined, "fact-list");
  list.append(...rows);
  section.append(element("h3", title), list);
  return section;
}

function fact(label, value, status, description) {
  const row = element("div");
  const name = element("dt", label);
  if (description) name.title = description;
  const detail = element("dd");
  detail.append(element("span", value, "readout"));
  if (status) {
    detail.dataset.state = status === "Passed" ? "pass" : "fail";
    detail.append(element("span", status, "fact-limit"));
  }
  row.append(name, detail);
  return row;
}

function renderRuns() {
  byId("empty-runs").hidden = runs.length > 0;
  byId("runs").replaceChildren(...runs.map((run) => {
    const row = element("li");
    const button = element("button");
    const input = workcell.inputs.find((item) => item.id === run.input_id);
    button.type = "button";
    button.setAttribute("aria-pressed", String(run.id === selectedRun?.id));
    button.append(
      element("span", input?.title || run.input_id, "run-name"),
      element("span", formatDate(run.created_at), "run-date"),
    );
    button.addEventListener("click", () => {
      if (input && currentInput?.id !== input.id) selectInput(input);
      selectRun(run);
      const selected = byId("runs").querySelector('[aria-pressed="true"]');
      selected?.focus();
    });
    row.append(button);
    return row;
  }));
}

function selectRun(run) {
  selectedRun = run;
  showEvaluation(run);
  renderRuns();
}

async function refreshRuns() {
  if (loadingRuns || !workcell) return;
  loadingRuns = true;
  const version = runListVersion;
  try {
    const result = await api("runs");
    if (version !== runListVersion) return;
    const listChanged = runs.length !== result.runs.length ||
      runs.some((run, index) => run.id !== result.runs[index]?.id);
    if (!listChanged) return;

    const followingNewest = !selectedRun || selectedRun.id === runs[0]?.id;
    runs = result.runs;
    const latest = runs.find((run) => run.input_id === currentInput?.id);
    if (followingNewest && latest) selectRun(latest);
    else renderRuns();
  } catch {
    if (runs.length === 0) {
      byId("empty-runs").textContent = "Could not load saved runs. The harness will retry.";
    }
  } finally {
    loadingRuns = false;
  }
}

async function runEvaluation() {
  if (!currentInput || running) return;
  const input = currentInput;
  running = true;
  runButton.disabled = true;
  inputSelect.disabled = true;
  setRunStatus("Evaluating the selected replay…");
  try {
    const run = await api("runs", { input_id: input.id });
    runListVersion += 1;
    runs = [run, ...runs.filter((saved) => saved.id !== run.id)];
    if (currentInput.id === input.id) selectRun(run);
    else renderRuns();
    setRunStatus("Evaluation saved.");
  } catch (error) {
    setRunStatus(error.message || "Evaluation could not be saved.", "error");
  } finally {
    running = false;
    runButton.disabled = false;
    inputSelect.disabled = false;
  }
}

function setCameraTransport() {
  const available = Number.isFinite(video.duration) && video.duration > 0;
  cameraPlay.disabled = !available;
  cameraPosition.disabled = !available;
  cameraPlay.textContent = video.paused ? "Play camera" : "Pause camera";
  cameraPosition.value = available ? Math.round(video.currentTime / video.duration * Number(cameraPosition.max)) : 0;
  const cameraTime = `${clock.format(video.currentTime)} s`;
  byId("camera-time").textContent = cameraTime;
  cameraPosition.setAttribute("aria-valuetext", cameraTime);
  drawChartCursor();
}

function loadCamera(stream) {
  const ready = stream?.state === "ready" && stream.url;
  byId("camera-panel").hidden = !ready;
  byId("camera-error").hidden = true;
  video.pause();
  if (ready) {
    video.style.transform = `rotate(${Number(stream.rotation_degrees) || 0}deg)`;
    if (video.getAttribute("src") !== stream.url) video.src = stream.url;
  } else {
    video.removeAttribute("src");
    video.load();
  }
  setCameraTransport();
}

async function loadTelemetry(stream, version) {
  const ready = stream?.state === "ready";
  byId("telemetry-panel").hidden = !ready;
  telemetry = undefined;
  chartScale = undefined;
  byId("chart-wrap").hidden = true;
  byId("chart-legend").hidden = true;
  jointSelect.disabled = true;
  jointSelect.replaceChildren();
  if (!ready) return;
  const note = byId("chart-note");
  note.textContent = "Loading recorded positions…";
  try {
    const data = await api("telemetry");
    if (version !== inputVersion) return;
    if (!data.joints.length || data.samples.length < 2) {
      note.textContent = "This recording has no usable joint positions.";
      return;
    }
    telemetry = data;
    jointSelect.replaceChildren(...data.joints.map((joint, index) =>
      new Option(joint.replaceAll("_", " "), String(index))
    ));
    jointSelect.disabled = false;
    byId("chart-wrap").hidden = false;
    byId("chart-legend").hidden = false;
    note.textContent = data.time_basis || "Time since the recording started.";
    drawChart();
  } catch (error) {
    if (version === inputVersion) note.textContent = error.message || "Joint positions unavailable.";
  }
}

function chartAxes(context, scale) {
  const { width, height, x, y, min, max, start, end } = scale;
  context.strokeStyle = "#d7dcd7";
  context.fillStyle = "#54615a";
  context.font = "10px ui-monospace, monospace";
  context.lineWidth = 1;
  for (const value of [max, (max + min) / 2, min]) {
    const py = y(value);
    context.beginPath();
    context.moveTo(42, py);
    context.lineTo(width - 12, py);
    context.stroke();
    context.fillText(`${Math.round(value)}°`, 4, py + 3);
  }
  context.fillText(`${clock.format(start)} s`, 42, height - 4);
  context.textAlign = "right";
  context.fillText(`${clock.format(end)} s`, x(end), height - 4);
  context.textAlign = "left";
}

function drawChart() {
  if (!telemetry || byId("telemetry-panel").hidden) return;
  const canvas = byId("chart");
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 80 || height < 40) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const context = canvas.getContext("2d");
  context.scale(dpr, dpr);

  const samples = telemetry.samples;
  const joint = Number(jointSelect.value);
  let min = Infinity;
  let max = -Infinity;
  for (const { measured, sent } of samples) {
    min = Math.min(min, measured[joint], sent[joint]);
    max = Math.max(max, measured[joint], sent[joint]);
  }
  const padding = Math.max(1, (max - min) * .07);
  min -= padding;
  max += padding;
  const start = samples[0].t;
  const end = samples.at(-1).t;
  const x = (t) => 42 + (t - start) / (end - start || 1) * (width - 54);
  const y = (value) => 10 + (max - value) / (max - min) * (height - 30);
  chartScale = { context, width, height, x, y, min, max, start, end };
  canvas.setAttribute(
    "aria-label",
    `${telemetry.joints[joint].replaceAll("_", " ")}. Measured and gateway commands from ${formatValue(start, "seconds")} to ${formatValue(end, "seconds")}. Scale ${Math.round(min)} to ${Math.round(max)} degrees.`,
  );
  drawChartCursor();
}

function drawChartCursor() {
  if (!chartScale || !telemetry) return;
  const { context, width, height, x, y } = chartScale;
  const joint = Number(jointSelect.value);
  context.clearRect(0, 0, width, height);
  chartAxes(context, chartScale);
  for (const [key, color, dash] of [
    ["measured", "#20594a", []],
    ["sent", "#a43e1b", [4, 3]],
  ]) {
    context.beginPath();
    context.strokeStyle = color;
    context.lineWidth = 1.5;
    context.setLineDash(dash);
    telemetry.samples.forEach((sample, index) => {
      const method = index === 0 ? "moveTo" : "lineTo";
      context[method](x(sample.t), y(sample[key][joint]));
    });
    context.stroke();
  }
  context.setLineDash([]);
  const position = video.currentTime;
  const samples = telemetry.samples;
  if (!video.src || position < samples[0].video_t || position > samples.at(-1).video_t) return;
  const sample = samples.find((row) => row.video_t >= position);
  context.beginPath();
  context.strokeStyle = "#54615a";
  context.lineWidth = 1;
  context.moveTo(x(sample.t), 10);
  context.lineTo(x(sample.t), height - 20);
  context.stroke();
}

function selectInput(input) {
  currentInput = input;
  const version = ++inputVersion;
  inputSelect.value = input.id;
  byId("replay-name").textContent = input.title;
  renderStreams(input.streams);
  selectRun(runs.find((run) => run.input_id === input.id));
  void loadSimulation(input, version);

  const camera = input.streams.find((stream) => stream.kind === "video" || stream.url?.endsWith(".mp4"));
  const jointStream = input.streams.find((stream) =>
    stream.kind === "telemetry" || stream.url === "/api/v1/telemetry"
  );
  byId("recorded-inputs").hidden = !(camera?.state === "ready" || jointStream?.state === "ready");
  loadCamera(camera);
  void loadTelemetry(jointStream, version);
}

async function connect() {
  retryButton.hidden = true;
  try {
    workcell = await api("workcell");
    byId("workcell-title").textContent = workcell.title;
    connection.dataset.state = "online";
    connection.textContent = "Local harness connected";
    inputSelect.replaceChildren(...workcell.inputs.map((input) => new Option(input.title, input.id)));
    inputSelect.disabled = workcell.inputs.length === 0;
    runButton.disabled = workcell.inputs.length === 0;
    if (workcell.inputs.length > 0) {
      selectInput(workcell.inputs[0]);
      setRunStatus("Audit the saved inputs and keep a local run receipt.");
    } else {
      setRunStatus("This workcell has no replay inputs.", "error");
    }
    await refreshRuns();
  } catch (error) {
    connection.dataset.state = "error";
    connection.textContent = "Local harness unavailable";
    stageNote.textContent = "Connect to the harness to open a replay.";
    setRunStatus(error.message || "Could not connect.", "error");
    retryButton.hidden = false;
  }
}

inputSelect.addEventListener("change", () => {
  const input = workcell.inputs.find((item) => item.id === inputSelect.value);
  if (input) selectInput(input);
});
runButton.addEventListener("click", runEvaluation);
retryButton.addEventListener("click", connect);
playButton.addEventListener("click", () => viewer.toggle());
endButton.addEventListener("click", () => seekSimulation(1));
resetView.addEventListener("click", () => viewer.resetCamera());
simulationPosition.addEventListener("input", () =>
  seekSimulation(Number(simulationPosition.value) / Number(simulationPosition.max))
);
["loadedmetadata", "timeupdate", "play", "pause", "ended", "emptied"].forEach((event) =>
  video.addEventListener(event, setCameraTransport)
);
video.addEventListener("error", () => {
  if (byId("camera-panel").hidden) return;
  const notice = byId("camera-error");
  notice.hidden = false;
  notice.textContent = "The recorded camera could not be played.";
});
cameraPlay.addEventListener("click", async () => {
  if (!video.paused) {
    video.pause();
    return;
  }
  try {
    await video.play();
  } catch {
    const notice = byId("camera-error");
    notice.hidden = false;
    notice.textContent = "The recorded camera could not be played.";
  }
});
cameraPosition.addEventListener("input", () => {
  video.currentTime = Number(cameraPosition.value) / Number(cameraPosition.max) * video.duration;
});
jointSelect.addEventListener("change", drawChart);
new ResizeObserver(drawChart).observe(byId("chart-wrap"));
window.addEventListener("focus", refreshRuns);
window.setInterval(() => {
  if (document.visibilityState === "visible") void refreshRuns();
}, 3500);

void connect();
