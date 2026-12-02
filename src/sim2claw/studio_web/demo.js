const bundle = "/publication/pawn_bg_ranked_grasp_v1";
const byId = (id) => document.getElementById(id);
const sample = byId("sample");
const stage = byId("stage");
const stageStatus = byId("stage-status");
const playback = byId("play");
const timeline = byId("timeline");
const resetView = byId("reset-view");
const phaseButtons = byId("phase-buttons");
const secondsFormat = new Intl.NumberFormat("en", { minimumIntegerDigits: 2 });
const phases = [
  ["Approach", "Approach"],
  ["Grasp", "Grasp"],
  ["Lift And Transport", "Lift and transport"],
];
// Side view of the bundled board so the arm does not obscure the pawn.
const cameraView = {
  position: [0.56, 1.02, 1.47],
  target: [-0.133, 0.55, 0.87],
  fov_degrees: 34,
};

let episodes = [];
let viewer;
let selection = 0;

function formatTime(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${secondsFormat.format(whole % 60)}`;
}

function millimeters(meters) {
  if (!Number.isFinite(meters)) return "Unavailable";
  const mm = meters * 1000;
  return mm > 0 && mm < 1 ? "<1 mm" : `${Math.round(mm)} mm`;
}

function setPlaying(playing) {
  playback.classList.toggle("is-playing", playing);
  byId("play-label").textContent = playing ? "Pause" : "Play";
}

function setControlsEnabled(enabled) {
  for (const control of [playback, timeline, resetView, ...phaseButtons.children]) {
    control.disabled = !enabled;
  }
}

function showTime({ current, duration, fraction }) {
  timeline.value = Math.round(fraction * Number(timeline.max));
  const label = `${formatTime(current)} / ${formatTime(duration)}`;
  timeline.setAttribute("aria-valuetext", label);
  byId("timecode").textContent = label;
}

function showResult(episode, traceUrl) {
  const verdict = byId("verdict");
  const passed = episode.task_consequence_success;
  const lifted = episode.piece_lifted;
  verdict.dataset.success = String(passed);
  verdict.textContent = passed ? "Task passed" : "Task criteria not met";
  const [source, destination] = episode.move_label.split(" → ");
  const outcome = episode.lift_and_transport
    ? "It lifted the pawn and moved it toward the target."
    : lifted
      ? "It lifted the pawn."
      : "The pawn did not lift.";
  byId("observation").textContent = `The arm tried to move the pawn from ${source} to ${destination}. ${outcome}`;

  const metrics = episode.metrics;
  byId("peak-lift").textContent = millimeters(metrics.maximum_piece_rise_m);
  byId("target-distance").textContent = millimeters(metrics.final_target_distance_m);
  byId("other-displacement").textContent = millimeters(metrics.maximum_other_piece_displacement_m);
  byId("source-episode").textContent = episode.recording_id;
  byId("trace-link").href = traceUrl;
  byId("empty-result").hidden = true;
  byId("results").hidden = false;
}

function jumpTo(fraction) {
  viewer.pause();
  viewer.setFraction(fraction);
}

function showPhaseButtons(episode) {
  const jumps = [];
  for (const [name, label] of phases) {
    const matches = episode.phase_segments.filter((segment) => segment.name === name);
    // Jump to the first sustained phase when short transitions repeat a label.
    const phase = matches.find((segment) => segment.end - segment.start >= 0.005) ?? matches[0];
    if (phase) jumps.push([label, (phase.start + phase.end) / 2]);
  }
  jumps.push(["Final position", 1]);

  phaseButtons.replaceChildren(...jumps.map(([label, fraction]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = true;
    button.textContent = label;
    button.addEventListener("click", () => jumpTo(fraction));
    return button;
  }));
}

async function showEpisode(episode) {
  const request = ++selection;
  const traceName = episode.state_trace.state_trace_path.split("/").at(-1);
  const traceUrl = `${bundle}/episodes/${encodeURIComponent(traceName)}`;
  viewer?.pause();
  stage.dataset.state = "loading";
  stageStatus.textContent = "Loading sample replay…";
  showResult(episode, traceUrl);
  showPhaseButtons(episode);
  setPlaying(false);
  setControlsEnabled(false);
  showTime({ current: 0, duration: episode.state_trace.duration_seconds, fraction: 0 });

  if (!viewer) {
    try {
      const { ThreeReplayViewer } = await import("./studio3d.js");
      if (request !== selection) return;
      viewer = new ThreeReplayViewer({ canvas: byId("replay-canvas"), cameraView });
      viewer.onTime = showTime;
      viewer.onPlayState = setPlaying;
    } catch (error) {
      if (request !== selection) return;
      stage.dataset.state = "unavailable";
      stageStatus.textContent = "3D viewer unavailable. Showing a workcell still.";
      console.warn("Could not start the 3D viewer", error);
      return;
    }
  }

  try {
    await viewer.load({
      scene_url: `${bundle}/scene_manifest.json`,
      trace_url: traceUrl,
    });
    if (request !== selection) return;
    // Loading the already displayed episode can reuse the viewer's scene.
    // Always return that episode's playhead to the start when selected.
    viewer.setFraction(0);
    stage.dataset.state = "ready";
    stageStatus.textContent = "Drag to rotate · scroll or pinch to zoom";
    setControlsEnabled(true);
  } catch (error) {
    if (request !== selection) return;
    stage.dataset.state = "unavailable";
    stageStatus.textContent = "Replay could not load. Choose another sample or reload.";
    console.warn("Could not load the replay", error);
  }
}

async function start() {
  try {
    const response = await fetch(`${bundle}/gallery_manifest.json`);
    if (!response.ok) throw new Error(`Gallery HTTP ${response.status}`);
    const gallery = await response.json();
    if (gallery.schema_version !== "sim2claw.pawn_bg_ranked_grasp_gallery.v1" || !gallery.episodes?.length) {
      throw new Error("The sample gallery is missing or unrecognized.");
    }
    episodes = gallery.episodes;
  } catch (error) {
    stage.dataset.state = "unavailable";
    stageStatus.textContent = "Samples could not load. Reload to try again.";
    byId("empty-result").textContent = "Sample results are unavailable.";
    console.warn("Could not load the sample gallery", error);
    return;
  }

  sample.replaceChildren(...episodes.map((episode, index) => new Option(
    `${episode.move_label}`, String(index),
  )));
  sample.disabled = false;
  await showEpisode(episodes[0]);
}

sample.addEventListener("change", () => showEpisode(episodes[Number(sample.value)]));
playback.addEventListener("click", () => viewer.toggle());
timeline.addEventListener("input", () => jumpTo(Number(timeline.value) / Number(timeline.max)));
resetView.addEventListener("click", () => viewer.resetCamera());

start();
