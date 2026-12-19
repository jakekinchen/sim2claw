import { PendantStage3D } from "./pendant3d.js";

const CAMERA_IDS = ["logitech_overhead", "innomaker_833", "innomaker_312"];
const MAX_VALID_SKEW_MS = 100.0;
const JOINT_NAMES = ["Pan", "Lift", "Elbow", "W.Pitch", "W.Roll", "Gripper"];

const dom = {
  shell: document.getElementById("app-shell"),
  modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
  episodeSelect: document.getElementById("episode-select"),
  badgeReadonly: document.getElementById("badge-readonly"),
  badgeProof: document.getElementById("badge-proof"),
  badgeIntent: document.getElementById("badge-intent"),
  badgeOutcome: document.getElementById("badge-outcome"),
  episodeTitle: document.getElementById("episode-title"),
  provenanceNote: document.getElementById("provenance-note"),
  camSyncChip: document.getElementById("cam-sync-chip"),
  camButtons: Array.from(document.querySelectorAll("[data-cam-view]")),
  camSingleWrap: document.getElementById("camera-single-wrap"),
  camVideoMain: document.getElementById("cam-video-main"),
  camImgMain: document.getElementById("cam-img-main"),
  camOverlayCanvas: document.getElementById("cam-overlay-canvas"),
  camMissingOverlay: document.getElementById("cam-missing-overlay"),
  camMissingTitle: document.getElementById("cam-missing-title"),
  camMissingDetail: document.getElementById("cam-missing-detail"),
  camHudBadge: document.getElementById("cam-hud-badge"),
  camHudBottom: document.getElementById("cam-hud-bottom"),
  camGrid3: document.getElementById("camera-grid3"),
  twinPoseChip: document.getElementById("twin-pose-chip"),
  toggleGhost: document.getElementById("toggle-ghost"),
  presetButtons: Array.from(document.querySelectorAll("[data-3d-preset]")),
  twinCanvas: document.getElementById("twin-canvas"),
  legendSolidLabel: document.getElementById("legend-solid-label"),
  twinNoMotionBanner: document.getElementById("twin-no-motion-banner"),
  twinNoMotionDetail: document.getElementById("twin-no-motion-detail"),
  playBtn: document.getElementById("play-btn"),
  stepBackBtn: document.getElementById("step-back-btn"),
  stepFwdBtn: document.getElementById("step-fwd-btn"),
  resetBtn: document.getElementById("reset-btn"),
  scrubSlider: document.getElementById("scrub-slider"),
  scrubberMarkers: document.getElementById("scrubber-markers"),
  clockReadout: document.getElementById("clock-readout"),
  phaseReadout: document.getElementById("phase-readout"),
  hostClockReadout: document.getElementById("host-clock-readout"),
  stopStateReadout: document.getElementById("stop-state-readout"),
  speedButtons: Array.from(document.querySelectorAll("[data-speed]")),
  targetModeChip: document.getElementById("target-mode-chip"),
  intentBody: document.getElementById("intent-body"),
  primitiveCountChip: document.getElementById("primitive-count-chip"),
  primitivesBody: document.getElementById("primitives-body"),
  opticalStatusChip: document.getElementById("optical-status-chip"),
  telemetryChart: document.getElementById("telemetry-chart"),
  chartEmpty: document.getElementById("chart-empty"),
  metricsBody: document.getElementById("metrics-body"),
  hashesSummary: document.getElementById("hashes-summary"),
  hashesBody: document.getElementById("hashes-body"),
};

const state = {
  bootstrap: null,
  catalog: null,
  scores: null,
  episodesList: [],
  filteredMode: "all",
  episode: null,
  episodeCache: new Map(),
  camView: "logitech_overhead",
  playing: false,
  speed: 1.0,
  currentTimeS: 0.0,
  durationS: 0.0,
  lastRafMs: null,
  showGhost: true,
  stage3d: null,
  stage3dReady: false,
  lastSeekVideoTs: new Map(),
};

function esc(val) {
  return String(val ?? "—")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return "unknown";
  return `${Number(val).toFixed(digits)}${suffix}`;
}

function fmtVec(arr, digits = 2, suffix = "") {
  if (!Array.isArray(arr) || !arr.length) return "unknown";
  return `[${arr.map((x) => (Number.isFinite(Number(x)) ? Number(x).toFixed(digits) : "null")).join(", ")}]${suffix}`;
}

function binarySearchNearest(sortedArr, target) {
  if (!Array.isArray(sortedArr) || sortedArr.length === 0) return -1;
  let lo = 0;
  let hi = sortedArr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedArr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(sortedArr[lo - 1] - target) <= Math.abs(sortedArr[lo] - target)) {
    return lo - 1;
  }
  return lo;
}

function nearestTimelineIndex(tSec) {
  const tl = state.episode?.timeline || [];
  if (!tl.length) return -1;
  let lo = 0;
  let hi = tl.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (tl[mid].t_s < tSec) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(tl[lo - 1].t_s - tSec) <= Math.abs(tl[lo].t_s - tSec)) {
    return lo - 1;
  }
  return lo;
}

function nearestCameraFrameMeta(camMeta, tSec) {
  if (!camMeta || !camMeta.available) {
    return { available: false, frame: null, skewMs: null, gap: true, reason: camMeta?.missing_reason || "unavailable" };
  }
  if (camMeta.snapshot_only) {
    return {
      available: true,
      snapshotOnly: true,
      frame: camMeta.decision_frame?.frame ?? 0,
      skewMs: 0.0,
      gap: false,
      reason: null,
    };
  }
  const times = camMeta.frame_t_rel_s || [];
  if (!times.length) {
    return { available: false, frame: null, skewMs: null, gap: true, reason: "no_frame_timestamps" };
  }
  const idx = binarySearchNearest(times, tSec);
  const skewMs = (times[idx] - tSec) * 1000.0;
  const gap = Math.abs(skewMs) > MAX_VALID_SKEW_MS;
  return {
    available: true,
    snapshotOnly: false,
    frame: gap ? null : idx,
    nearestFrame: idx,
    skewMs,
    gap,
    reason: gap ? `outside_coverage_or_gap (${skewMs.toFixed(1)} ms)` : null,
  };
}

function mediaUrl(epId, relpath) {
  if (!relpath) return null;
  const fname = relpath.split("/").pop();
  return `/api/targeting-replay/media/${encodeURIComponent(epId)}/${encodeURIComponent(fname)}`;
}

function updateShellDataAttrs() {
  if (!dom.shell) return;
  dom.shell.dataset.mode = state.filteredMode;
  dom.shell.dataset.episodeId = state.episode?.episode_id || "";
  dom.shell.dataset.proofClass = state.episode?.proof_class || "";
  dom.shell.dataset.intentProvenance = state.episode?.intent_provenance || "";
  dom.shell.dataset.timeS = state.currentTimeS.toFixed(3);
  dom.shell.dataset.durationS = state.durationS.toFixed(3);
  dom.shell.dataset.playing = String(state.playing);
  dom.shell.dataset.speed = String(state.speed);
  dom.shell.dataset.camView = state.camView;
  dom.shell.dataset.readOnly = "true";
}

function populateEpisodePicker() {
  const mode = state.filteredMode;
  const list = state.episodesList.filter((e) => mode === "all" || e.targeting_mode === mode);
  const prevId = state.episode?.episode_id;

  const groups = new Map();
  for (const item of list) {
    const isPhys = item.proof_class.startsWith("physical_");
    const grp = isPhys
      ? "Physical Robot Recordings"
      : item.proof_class === "offline_single_image_visual_selection"
        ? "Single-Image Visual Selection (Codex Observer · Unscored, No Motion)"
        : item.proof_class === "offline_recording_audit"
          ? "Offline Recording Audits (Gyroid Dec 14)"
          : "Fresh Offline Software Trials (Fake-Gateway Sim)";
    if (!groups.has(grp)) groups.set(grp, []);
    groups.get(grp).push(item);
  }

  dom.episodeSelect.innerHTML = "";
  for (const [label, items] of groups.entries()) {
    const og = document.createElement("optgroup");
    og.label = label;
    for (const it of items) {
      const opt = document.createElement("option");
      opt.value = it.episode_id;
      const statusTag = String(it.outcome_status || "unknown").toUpperCase();
      opt.textContent = `[${statusTag}] ${it.title}`;
      og.appendChild(opt);
    }
    dom.episodeSelect.appendChild(og);
  }

  const targetId = list.some((e) => e.episode_id === prevId) ? prevId : list[0]?.episode_id;
  if (targetId) {
    dom.episodeSelect.value = targetId;
    if (targetId !== prevId) {
      loadEpisode(targetId);
    }
  }
}

async function loadEpisode(episodeId) {
  pausePlayback();
  let ep = state.episodeCache.get(episodeId);
  if (!ep) {
    const resp = await fetch(`/api/targeting-replay/episodes/${encodeURIComponent(episodeId)}`, {
      cache: "no-store",
    });
    if (!resp.ok) throw new Error(`Failed to load episode ${episodeId}`);
    ep = await resp.json();
    state.episodeCache.set(episodeId, ep);
  }
  state.episode = ep;
  state.currentTimeS = 0.0;
  state.durationS = Math.max(0.0, Number(ep.clock_alignment?.duration_s || 0));
  state.lastSeekVideoTs.clear();

  dom.scrubSlider.min = "0";
  dom.scrubSlider.max = String(Math.max(0.01, state.durationS));
  dom.scrubSlider.step = state.durationS > 0 ? "0.02" : "0.01";
  dom.scrubSlider.value = "0";
  dom.scrubSlider.disabled = state.durationS <= 0;

  // Header & provenance badges
  dom.episodeTitle.textContent = ep.title || ep.episode_id;
  dom.provenanceNote.textContent = ep.provenance_note || "";

  const isPhys = String(ep.proof_class).startsWith("physical_");
  const isAudit = ep.proof_class === "offline_recording_audit";
  const isObserver = ep.proof_class === "offline_single_image_visual_selection";
  dom.badgeProof.textContent = ep.proof_class.replace(/_/g, " ");
  dom.badgeProof.className = `badge badge-proof ${isPhys ? "is-physical" : isObserver ? "is-observer" : isAudit ? "is-audit" : "is-sim"}`;

  dom.badgeIntent.textContent = String(ep.intent_provenance || "unknown").replace(/_/g, " ");
  const outStatus = String(ep.outcome?.status || "unknown");
  dom.badgeOutcome.textContent = isObserver ? "unscored (unknown)" : outStatus;
  dom.badgeOutcome.className = `badge badge-outcome is-${outStatus}`;

  dom.targetModeChip.textContent = isObserver
    ? "codex single-image choice"
    : String(ep.targeting_mode || "").replace(/_/g, " ");
  dom.legendSolidLabel.textContent = isPhys
    ? "Solid · Measured Physical Encoders (left arm)"
    : isObserver
      ? "Solid · Unobserved Rest (No Paired Motion)"
      : "Solid · Simulated Measured Encoders (left arm)";

  // Pick best default available camera for this episode
  const cams = ep.cameras || {};
  if (state.camView !== "grid3" && !cams[state.camView]?.available) {
    const firstAvail = CAMERA_IDS.find((c) => cams[c]?.available) || "logitech_overhead";
    setCameraView(firstAvail, false);
  }

  bindMediaElements();
  renderScrubberMarkers();
  renderIntentCard();
  renderPrimitivesCard();
  renderMetricsAndHashes();
  configure3DSceneForEpisode();
  syncAllToTime(0.0, true);
  updateShellDataAttrs();
}

function bindMediaElements() {
  const ep = state.episode;
  if (!ep) return;
  const cams = ep.cameras || {};

  // Bind single camera view
  const camId = state.camView === "grid3" ? "logitech_overhead" : state.camView;
  const meta = cams[camId];
  const vidUrl = meta?.video_relpath ? mediaUrl(ep.episode_id, meta.video_relpath) : null;
  const imgUrl = meta?.poster_relpath ? mediaUrl(ep.episode_id, meta.poster_relpath) : null;

  if (vidUrl) {
    if (dom.camVideoMain.dataset.srcUrl !== vidUrl) {
      dom.camVideoMain.src = vidUrl;
      dom.camVideoMain.dataset.srcUrl = vidUrl;
      dom.camVideoMain.load();
    }
    dom.camVideoMain.hidden = false;
    dom.camImgMain.hidden = true;
  } else if (imgUrl) {
    dom.camVideoMain.pause();
    dom.camVideoMain.removeAttribute("src");
    dom.camVideoMain.dataset.srcUrl = "";
    dom.camVideoMain.hidden = true;
    dom.camImgMain.src = imgUrl;
    dom.camImgMain.hidden = false;
  } else {
    dom.camVideoMain.pause();
    dom.camVideoMain.hidden = true;
    dom.camImgMain.hidden = true;
  }

  // Bind 3-up grid elements
  for (const cid of CAMERA_IDS) {
    const m = cams[cid];
    const vEl = dom.camGrid3.querySelector(`[data-grid-video="${cid}"]`);
    const iEl = dom.camGrid3.querySelector(`[data-grid-img="${cid}"]`);
    const eEl = dom.camGrid3.querySelector(`[data-grid-empty="${cid}"]`);
    const vUrl = m?.video_relpath ? mediaUrl(ep.episode_id, m.video_relpath) : null;
    const iUrl = m?.poster_relpath ? mediaUrl(ep.episode_id, m.poster_relpath) : null;
    if (vUrl) {
      if (vEl.dataset.srcUrl !== vUrl) {
        vEl.src = vUrl;
        vEl.dataset.srcUrl = vUrl;
        vEl.load();
      }
      vEl.hidden = false;
      iEl.hidden = true;
      eEl.hidden = true;
    } else if (iUrl) {
      vEl.pause();
      vEl.hidden = true;
      iEl.src = iUrl;
      iEl.hidden = false;
      eEl.hidden = true;
    } else {
      vEl.pause();
      vEl.hidden = true;
      iEl.hidden = true;
      eEl.hidden = false;
      eEl.textContent = m?.missing_reason ? `Unavailable (${m.missing_reason})` : "Camera unavailable";
    }
  }
}

function renderScrubberMarkers() {
  dom.scrubberMarkers.innerHTML = "";
  const dur = state.durationS;
  if (!state.episode || dur <= 0) return;
  for (const call of state.episode.primitive_calls || []) {
    const pct = Math.max(0, Math.min(100, (Number(call.started_t_s || 0) / dur) * 100));
    const tick = document.createElement("span");
    tick.className = `scrub-tick ${call.accepted ? "" : "is-refused"}`;
    tick.style.left = `${pct}%`;
    tick.title = `${call.action} @ ${Number(call.started_t_s || 0).toFixed(2)}s (${call.status})`;
    dom.scrubberMarkers.appendChild(tick);
  }
}

function renderIntentCard() {
  const ep = state.episode;
  if (!ep) return;
  const ts = ep.target_spec || {};
  const mode = ep.targeting_mode;
  const parts = [];

  if (mode === "pose_matching") {
    const origin = ts.ui_gesture_origin || ep.intent_provenance;
    const isReconstructed = origin === "reconstructed_ui_intent";
    parts.push(
      `<div class="callout ${isReconstructed ? "is-warn" : "is-ok"}">` +
        `<strong>UI Gesture Origin:</strong> <code>${esc(origin)}</code>` +
        (isReconstructed
          ? " — Digital target reconstructed from executed plan; NOT an original recorded UI drag gesture."
          : " — Simulated digital UI target through unmodified gateway.") +
        `</div>`
    );
    parts.push(
      `<table class="kv-table">` +
        `<tr><th>Target</th><td>${esc(ts.description)}</td></tr>` +
        `<tr><th>Frame / Cal</th><td>${esc(ts.frame)} · ${esc(ts.calibration_revision)}</td></tr>` +
        `<tr><th>Desired TCP (m)</th><td>${esc(fmtVec(ts.desired_tcp_xyz_m, 4))}</td></tr>` +
        `<tr><th>Desired Joints (°)</th><td>${esc(fmtVec(ts.desired_joints_deg, 2))}</td></tr>` +
        `<tr><th>Plan SHA-256</th><td>${esc(ep.plan?.plan_sha256 ? ep.plan.plan_sha256.slice(0, 16) + "…" : "not recorded (legacy script)")}</td></tr>` +
        `</table>`
    );
    parts.push(`<div id="live-joints-table"></div>`);
  } else if (mode === "point_selection") {
    parts.push(
      `<div class="callout is-warn">` +
        `<strong>Depth Assumption (Pixel ≠ Depth):</strong> ${esc(ts.depth_assumption)}` +
        `</div>`
    );
    parts.push(
      `<table class="kv-table">` +
        `<tr><th>Source View &amp; Pixel</th><td>${esc(ts.source_view)} · uv=${esc(fmtVec(ts.pixel_uv, 1, " px"))}</td></tr>` +
        `<tr><th>Pixel Supplies Depth?</th><td><strong>${String(ts.pixel_supplies_depth)}</strong> (ray only)</td></tr>` +
        `<tr><th>Registration Rev</th><td>${esc(ts.registration_revision || "UNAVAILABLE")} (RMSE ${fmtNum(ts.registration_reproj_rmse_px, 3, " px")})</td></tr>` +
        `<tr><th>Decision Frame</th><td>#${esc(ts.decision_frame_id ?? "—")} · sha ${esc(ts.decision_frame_sha256 ? ts.decision_frame_sha256.slice(0, 12) + "…" : "—")}</td></tr>` +
        `<tr><th>Mapped Board / Sq</th><td>${esc(ts.mapped_square || "unresolved")} · fr=${esc(fmtVec(ts.mapped_board_fr_mm, 2, " mm"))}</td></tr>` +
        `<tr><th>Mapped XYZ (m)</th><td>${esc(fmtVec(ts.mapped_board_xyz_m, 4))}</td></tr>` +
        `<tr><th>Hover &amp; Target TCP</th><td>+${fmtNum((ts.hover_height_m || 0) * 1000, 1, " mm")} -> ${esc(fmtVec(ts.target_tcp_xyz_m, 4, " m"))}</td></tr>` +
        `<tr><th>Planned Gripper (°)</th><td>${esc(fmtVec(ts.planned_gripper_pose?.joints_deg, 1))}</td></tr>` +
        `</table>`
    );
  } else if (ep.proof_class === "offline_single_image_visual_selection") {
    const obs = ts.observer_comparison || {};
    parts.push(
      `<div class="callout is-warn">` +
        `<strong>Additional Labeled Codex Choice (Single Archived RGB Only):</strong> ` +
        `No paired robot movement, no depth or board-plane projection, and no scored outcome. ` +
        `Kept strictly separate from Neon's offline agent trials and the separate physical lift (` +
        `<code>pose-startup-IbPFBZRf</code>). <code>Observer/</code> left unchanged.` +
        `</div>`
    );
    parts.push(
      `<table class="kv-table">` +
        `<tr><th>Prompt Class</th><td><code>${esc(ts.prompt_class)}</code> (visual description — NOT a fixed C2 test)</td></tr>` +
        `<tr><th>Frozen Question</th><td>${esc(ts.natural_language_prompt)}</td></tr>` +
        `<tr><th>Actor &amp; Timing</th><td>${esc(ts.selection_actor)} · Δt=${fmtNum(ts.selection_latency_s, 2, " s")} after frozen goal</td></tr>` +
        `<tr><th>Selection Pixel</th><td><strong>${esc(fmtVec(ts.selection_px, 0, " px"))}</strong> on ${esc(fmtVec(ts.image_wh, 0, " px"))} · head box ${esc(fmtVec(ts.approximate_head_box_xyxy, 0))}</td></tr>` +
        `<tr><th>Next Pawn Head X</th><td>${esc(ts.next_visible_pawn_head_x_px)} px (horizontal separation: ${ts.next_visible_pawn_head_x_px && ts.selection_px ? `${(Number(ts.next_visible_pawn_head_x_px) - Number(ts.selection_px[0])).toFixed(0)} px` : "—"})</td></tr>` +
        `<tr><th>Depth &amp; Motion</th><td>pixel_supplies_depth=<strong>false</strong> · paired_motion=<strong>null</strong> · robot_commands=<strong>${esc(ts.robot_commands)}</strong> · score=<strong>null</strong></td></tr>` +
        `<tr><th>Visual Rationale</th><td>${esc(ts.selection_description)}</td></tr>` +
        `</table>`
    );
    if (obs.observer_viewer_rel_url) {
      parts.push(
        `<div><a id="observer-viewer-link" class="observer-link" href="${esc(obs.observer_viewer_rel_url)}" target="_blank" rel="noopener">` +
          `Open Observer/Targeting.html (read-only interactive comparison) ↗</a></div>`
      );
    }
    const cmpRows = obs.rows || [];
    if (cmpRows.length) {
      const trs = cmpRows
        .map(
          (r, idx) =>
            `<tr class="${idx === 0 ? "is-current" : ""}">` +
            `<td><strong>${esc(r.record)}</strong></td>` +
            `<td>${esc(r.task_type)}</td>` +
            `<td>${esc(r.depth_and_motion)}</td>` +
            `<td>${esc(r.outcome_and_score)}</td>` +
            `</tr>`
        )
        .join("");
      parts.push(
        `<table class="compare-table" id="observer-comparison-table">` +
          `<thead><tr><th>Separate Record</th><th>Task / Prompt Class</th><th>Depth &amp; Motion</th><th>Score / Proof</th></tr></thead>` +
          `<tbody>${trs}</tbody></table>`
      );
    }
  } else {
    const out = ep.outcome || {};
    const isAgent = ep.intent_provenance === "camera_only_agent";
    parts.push(
      `<div class="callout ${isAgent ? "is-ok" : "is-warn"}">` +
        `<strong>Source:</strong> <code>${esc(ep.intent_provenance)}</code> · ` +
        `Privileged coords: <strong>${String(ts.privileged_coords_used)}</strong> · ` +
        `Future obs: <strong>${String(ts.future_observations_used)}</strong> · ` +
        `Private reasoning logged: <strong>${String(ts.private_reasoning_logged)}</strong>` +
        `</div>`
    );
    parts.push(
      `<table class="kv-table">` +
        (ts.prompt_class
          ? `<tr><th>Prompt Class</th><td><code>${esc(ts.prompt_class)}</code>${ts.prompt_class === "named_square_prompt" ? " (named square — distinct from visual-description choice)" : ""}</td></tr>`
          : "") +
        `<tr><th>Target Request</th><td>${esc(ts.natural_language_prompt || ts.natural_language_target)}</td></tr>` +
        `<tr><th>Decision Frame</th><td>#${esc(ts.decision_frame_id ?? "unresolved")} · timing proven=${String(ts.decision_timing_proven)}</td></tr>` +
        `<tr><th>${isAgent ? "Selected / Expected" : "Source -> Dest"}</th><td>${
          isAgent
            ? `${esc(ts.selected_square || "REFUSED/NONE")} / ${esc(ts.expected_square || "refusal expected")}`
            : `${esc(ts.selected_square || "—")} -> ${esc(ts.destination_square || "—")} (scripted)`
        }</td></tr>` +
        `<tr><th>Stage Breakdown</th><td>Select=${esc(out.piece_selection_correct)} · Hover=${esc(out.unloaded_hover_passed)} · Moved=${esc(out.piece_moved_verified)}</td></tr>` +
        `<tr><th>Observable Match</th><td>${esc(ts.selection_rationale_summary)}</td></tr>` +
        `</table>`
    );
    const cands = ts.visible_candidates || [];
    if (cands.length) {
      const rows = cands
        .map(
          (c) =>
            `<tr class="${c.selected ? "is-selected" : ""}">` +
            `<td>${esc(c.square)}${c.selected ? " ★" : ""}</td>` +
            `<td>${esc(c.classification)}</td>` +
            `<td>${esc(fmtVec(c.pixel_uv, 0))}</td>` +
            `<td>${c.dE_p90 !== undefined && c.dE_p90 !== null ? fmtNum(c.dE_p90, 1) : "—"}</td>` +
            `</tr>`
        )
        .join("");
      parts.push(
        `<table class="cand-table"><thead><tr><th>Sq</th><th>Decision-Time Vision</th><th>UV (px)</th><th>dE90</th></tr></thead><tbody>${rows}</tbody></table>`
      );
    }
  }
  dom.intentBody.innerHTML = parts.join("");
}

function renderPrimitivesCard() {
  const calls = state.episode?.primitive_calls || [];
  dom.primitiveCountChip.textContent = `${calls.length} call${calls.length === 1 ? "" : "s"}`;
  if (!calls.length) {
    const isObs = state.episode?.proof_class === "offline_single_image_visual_selection";
    dom.primitivesBody.innerHTML = isObs
      ? `<div class="callout is-warn">0 robot commands / primitive calls (<code>execution_authorized=false</code>; single-image Codex visual selection only — no paired motion).</div>`
      : `<div class="callout is-warn">No primitive calls recorded.</div>`;
    return;
  }
  const html = calls
    .map((c, idx) => {
      const cls = [
        "prim-row",
        !c.accepted ? "is-refused" : "",
        c.recovery_of_invocation_id ? "is-recovery" : "",
      ]
        .filter(Boolean)
        .join(" ");
      return (
        `<div class="${cls}" data-prim-index="${idx}" data-seek-t="${Number(c.started_t_s || 0)}">` +
        `<div class="prim-row-top">` +
        `<span class="prim-action">${idx + 1}. ${esc(c.action)}${c.recovery_of_invocation_id ? " [RECOVERY]" : ""}</span>` +
        `<span class="prim-status ${c.accepted ? "ok" : "bad"}">${esc(c.status)}</span>` +
        `</div>` +
        `<div class="prim-meta">t=${fmtNum(c.started_t_s, 2)}→${fmtNum(c.ended_t_s, 2)}s · frame=${esc(c.frame)} · id=${esc(c.invocation_id)}</div>` +
        `<div class="prim-summary">${esc(c.result_summary || c.reason_code)}</div>` +
        `</div>`
      );
    })
    .join("");
  dom.primitivesBody.innerHTML = `<div class="prim-list">${html}</div>`;
  dom.primitivesBody.querySelectorAll(".prim-row").forEach((el) => {
    el.addEventListener("click", () => {
      const t = Number(el.dataset.seekT || 0);
      pausePlayback();
      syncAllToTime(t, true);
    });
  });
}

function renderMetricsAndHashes() {
  const ep = state.episode;
  if (!ep) return;
  const m = ep.metrics || {};
  const fk = m.encoder_fk || {};
  const opt = m.independent_optical || {};
  const sel = m.selection_accuracy || {};
  const stop = ep.stop_state || {};

  dom.opticalStatusChip.textContent = `Optical: ${opt.status || "unresolved"}`;

  const optVal =
    opt.status === "unresolved"
      ? "UNRESOLVED"
      : opt.hover_3d_err_mm !== null && opt.hover_3d_err_mm !== undefined
        ? `${fmtNum(opt.hover_3d_err_mm, 2, " mm")} (3D)`
        : opt.radial_err_mm !== null && opt.radial_err_mm !== undefined
          ? `${fmtNum(opt.radial_err_mm, 2, " mm")} (radial)`
          : "measured";

  dom.metricsBody.innerHTML =
    `<div class="metric-box"><div class="k">Encoder FK · Hold 3D</div><div class="v">${fmtNum(fk.hold_3d_mm, 3, " mm")}</div><div class="s">ΔXYZ: ${esc(fmtVec(fk.hold_signed_xyz_mm, 2, " mm"))}</div></div>` +
    `<div class="metric-box"><div class="k">Encoder FK · Peak Moving</div><div class="v">${fmtNum(fk.peak_moving_3d_mm, 3, " mm")}</div><div class="s">Elapsed: ${fmtNum(fk.elapsed_s, 2, " s")} · Park: ${fmtNum(fk.park_3d_mm, 2, " mm")}</div></div>` +
    `<div class="metric-box"><div class="k">Independent Optical</div><div class="v">${esc(optVal)}</div><div class="s">src=${esc(opt.source || "none")} · status=${esc(opt.status || "unresolved")}</div></div>` +
    `<div class="metric-box"><div class="k">Selection &amp; Stop State</div><div class="v">${sel.evaluated ? (sel.correct ? "CORRECT" : "WRONG") : "N/A"} · ${esc(stop.state)}</div><div class="s">torque_off=${esc(stop.all_six_torque_off)} · fail=${esc(ep.outcome?.failure_point || "none")}</div></div>`;

  // Clock alignment, unknowns, and SHA-256 hashes
  const ca = ep.clock_alignment || {};
  const camRows = Object.entries(ca.per_camera || {})
    .map(
      ([cid, info]) =>
        `<div><strong>${esc(cid)}:</strong> avail=${info.available} · idx=${info.frames_indexed} · dec=${info.frames_decoded} · med_skew=${fmtNum(info.median_skew_ms, 2, "ms")} · max_skew=${fmtNum(info.max_skew_ms, 2, "ms")} · drops=${info.dropped_frame_gap_count ?? 0}</div>`
    )
    .join("");
  const unknowns = (ca.unknowns || []).map((u) => `<code>${esc(u)}</code>`).join(", ") || "none";
  const hashRows = (ep.source_hashes || [])
    .slice(0, 12)
    .map((h) => `<div>[${esc(h.role)}] ${esc((h.sha256 || "missing").slice(0, 16))}… · ${esc(h.path.split("/").slice(-2).join("/"))}</div>`)
    .join("");

  dom.hashesSummary.textContent = `Clock Alignment, Unknowns (${(ca.unknowns || []).length}) & Source Hashes (${(ep.source_hashes || []).length})`;
  dom.hashesBody.innerHTML =
    `<div class="hash-list">` +
    `<div><strong>Clock:</strong> ${esc(ca.clock_source)} (t0=${fmtNum(ca.t0_host_monotonic_s, 3)}s)</div>` +
    camRows +
    `<div><strong>Unknowns:</strong> ${unknowns}</div>` +
    hashRows +
    `</div>`;
}

function configure3DSceneForEpisode() {
  if (!state.stage3dReady || !state.stage3d || !state.episode) return;
  const ep = state.episode;
  const tl = ep.timeline || [];
  const ts = ep.target_spec || {};

  // Disable interactive drag gizmo in read-only replay
  state.stage3d.setGizmoVisible(false);

  // Build trajectory points from measured TCP (or planned target)
  const pts = [];
  for (let i = 0; i < tl.length; i += Math.max(1, Math.floor(tl.length / 80))) {
    if (Array.isArray(tl[i].measured_tcp_xyz_m)) pts.push(tl[i].measured_tcp_xyz_m);
  }
  if (tl.length && Array.isArray(tl[tl.length - 1].measured_tcp_xyz_m)) {
    pts.push(tl[tl.length - 1].measured_tcp_xyz_m);
  }
  const okPlan = ep.outcome?.status !== "refused";
  if (typeof state.stage3d.setPlannedTrajectory === "function") {
    if (pts.length >= 2) {
      state.stage3d.setPlannedTrajectory(pts, okPlan);
    } else {
      state.stage3d.setPlannedTrajectory([], true);
    }
  }

  // Target marker beacon
  const reqTcp = ts.target_tcp_xyz_m || ts.desired_tcp_xyz_m || null;
  state.stage3d.showRequest(Array.isArray(reqTcp) ? reqTcp : null);

  // If no motion timeline exists, explicitly show the honest no-motion banner
  if (!tl.length) {
    dom.twinNoMotionBanner.hidden = false;
    if (ep.proof_class === "offline_single_image_visual_selection") {
      dom.twinNoMotionDetail.textContent =
        "Single archived overhead RGB visual selection only (Codex Observer): 0 robot commands, paired_motion=null, " +
        "no depth estimate, and score=null. Kept separate from Neon agent trials and the separate physical lift.";
    } else {
      dom.twinNoMotionDetail.textContent =
        `0 measured telemetry samples (${ep.outcome?.failure_point || ep.outcome?.status}). ` +
        "Solid arm stays at default rest posture (not a live observation); ghost arm shows planned/refused target if available.";
    }
    if (state.bootstrap?.home?.joints_rad) {
      state.stage3d.setActiveJoints(state.bootstrap.home.joints_rad);
    }
    const plannedRad = ts.planned_gripper_pose?.joints_rad || ts.desired_joints_rad;
    state.stage3d.setGhostJoints(plannedRad || state.bootstrap?.home?.joints_rad, Boolean(plannedRad && state.showGhost));
    state.stage3d.setSafetyFeedback({ planValid: okPlan, alignmentRatio: 0 });
  } else {
    dom.twinNoMotionBanner.hidden = true;
  }
}

function drawTelemetryChart(currentT) {
  const canvas = dom.telemetryChart;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const tl = state.episode?.timeline || [];
  if (!tl.length) {
    dom.chartEmpty.hidden = false;
    return;
  }
  dom.chartEmpty.hidden = true;

  const dur = Math.max(0.01, state.durationS);
  const padL = 36;
  const padR = 10;
  const padT = 12;
  const padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  let maxVal = 4.0;
  for (const row of tl) {
    if (Number.isFinite(row.tcp_error_3d_mm)) maxVal = Math.max(maxVal, row.tcp_error_3d_mm * 1.15);
  }
  maxVal = Math.min(80.0, Math.ceil(maxVal));

  // Grid & 3mm hold limit line
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 3; i += 1) {
    const y = padT + (plotH * i) / 3;
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
  }
  ctx.stroke();

  const y3 = padT + plotH * (1 - Math.min(1, 3.0 / maxVal));
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = "#15803d";
  ctx.beginPath();
  ctx.moveTo(padL, y3);
  ctx.lineTo(w - padR, y3);
  ctx.stroke();
  ctx.restore();

  // Plot 3D tracking error curve (skip nulls honestly — never draw 0.0 for missing!)
  ctx.strokeStyle = "#14181d";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  let penDown = false;
  for (const row of tl) {
    if (!Number.isFinite(row.tcp_error_3d_mm)) {
      penDown = false;
      continue;
    }
    const x = padL + (row.t_s / dur) * plotW;
    const y = padT + plotH * (1 - Math.min(1, row.tcp_error_3d_mm / maxVal));
    if (!penDown) {
      ctx.moveTo(x, y);
      penDown = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();

  // Axis labels
  ctx.fillStyle = "#55606e";
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillText(`${maxVal.toFixed(0)}mm`, 3, padT + 8);
  ctx.fillText("3mm", 6, Math.max(padT + 16, y3 + 3));
  ctx.fillText("0", 18, padT + plotH + 2);
  ctx.fillText("0s", padL, h - 5);
  ctx.fillText(`${dur.toFixed(1)}s`, w - padR - 30, h - 5);
  ctx.fillText("Encoder FK 3D Error (mm)", padL + 8, padT + 9);

  // Orange playhead line
  const px = padL + Math.max(0, Math.min(1, currentT / dur)) * plotW;
  ctx.strokeStyle = "#ed541a";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(px, padT - 2);
  ctx.lineTo(px, padT + plotH + 2);
  ctx.stroke();
}

function drawCameraOverlay(camId, camMeta, frameInfo, sample) {
  const canvas = dom.camOverlayCanvas;
  const wrap = dom.camSingleWrap;
  const w = Math.max(1, wrap.clientWidth);
  const h = Math.max(1, wrap.clientHeight);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  const ep = state.episode;
  if (!ep || !camMeta || !camMeta.available || frameInfo.gap) return;

  const srcW = Number(camMeta.source_width || camMeta.width || 1920);
  const srcH = Number(camMeta.source_height || camMeta.height || 1080);
  const scale = Math.min(w / srcW, h / srcH);
  const dispW = srcW * scale;
  const dispH = srcH * scale;
  const offX = (w - dispW) * 0.5;
  const offY = (h - dispH) * 0.5;
  const toCanvas = (uv) => [offX + Number(uv[0]) * scale, offY + Number(uv[1]) * scale];

  const ts = ep.target_spec || {};
  const mode = ep.targeting_mode;

  // Draw overlays aligned to overhead camera pixel space
  if (camId === "logitech_overhead") {
    if (mode === "point_selection" && Array.isArray(ts.pixel_uv)) {
      const [cx, cy] = toCanvas(ts.pixel_uv);
      // Crosshair & rings
      ctx.strokeStyle = "#ed541a";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cx, cy, 16, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx - 24, cy);
      ctx.lineTo(cx + 24, cy);
      ctx.moveTo(cx, cy - 24);
      ctx.lineTo(cx, cy + 24);
      ctx.stroke();

      // Callout box
      const label = `Click (${ts.pixel_uv[0].toFixed(0)}, ${ts.pixel_uv[1].toFixed(0)}) -> ${ts.mapped_square || "UNRESOLVED"} +${((ts.hover_height_m || 0) * 1000).toFixed(0)}mm`;
      const sub = "Ray ∩ Board Plane (z=0 ±3mm) · Pixel ≠ Depth";
      const bx = Math.min(w - 295, Math.max(10, cx + 22));
      const by = Math.max(38, cy - 36);
      ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
      ctx.fillRect(bx, by, 285, 36);
      ctx.strokeStyle = "#ed541a";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(bx, by, 285, 36);
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.fillText(label, bx + 7, by + 14);
      ctx.fillStyle = "#fbbf24";
      ctx.font = "10px ui-monospace, monospace";
      ctx.fillText(sub, bx + 7, by + 29);
    }

    if (ep.proof_class === "offline_single_image_visual_selection" && Array.isArray(ts.selection_px)) {
      const [cx, cy] = toCanvas(ts.selection_px);

      // Dashed vertical reference line for next visible pawn head x
      if (Number.isFinite(Number(ts.next_visible_pawn_head_x_px))) {
        const [nx, nyTop] = toCanvas([Number(ts.next_visible_pawn_head_x_px), 10]);
        const [, nyBot] = toCanvas([Number(ts.next_visible_pawn_head_x_px), 290]);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.9)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(nx, Math.max(offY + 4, nyTop));
        ctx.lineTo(nx, Math.min(offY + dispH - 50, nyBot));
        ctx.stroke();
        ctx.restore();
        const nTagY = Math.min(offY + dispH - 64, nyBot - 14);
        ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
        ctx.fillRect(nx + 5, nTagY, 122, 16);
        ctx.fillStyle = "#fde68a";
        ctx.font = "bold 9.5px ui-monospace, monospace";
        ctx.fillText(`next pawn x=${ts.next_visible_pawn_head_x_px}`, nx + 9, nTagY + 11);
      }

      // Approximate head box from selection.json
      if (Array.isArray(ts.approximate_head_box_xyxy) && ts.approximate_head_box_xyxy.length === 4) {
        const [x0, y0] = toCanvas([ts.approximate_head_box_xyxy[0], ts.approximate_head_box_xyxy[1]]);
        const [x1, y1] = toCanvas([ts.approximate_head_box_xyxy[2], ts.approximate_head_box_xyxy[3]]);
        ctx.save();
        ctx.setLineDash([3, 2]);
        ctx.strokeStyle = "#2dd4bf";
        ctx.lineWidth = 1.6;
        ctx.strokeRect(x0, y0, Math.max(2, x1 - x0), Math.max(2, y1 - y0));
        ctx.restore();
      }

      // Codex target reticle
      ctx.strokeStyle = "#14b8a6";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(cx, cy, 15, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#5eead4";
      ctx.beginPath();
      ctx.arc(cx, cy, 3.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(cx - 22, cy);
      ctx.lineTo(cx - 8, cy);
      ctx.moveTo(cx + 8, cy);
      ctx.lineTo(cx + 22, cy);
      ctx.moveTo(cx, cy - 22);
      ctx.lineTo(cx, cy - 8);
      ctx.moveTo(cx, cy + 8);
      ctx.lineTo(cx, cy + 22);
      ctx.stroke();

      // Callout box positioned cleanly over left margin with leader line so pawns stay 100% unobstructed
      const label = `Codex Choice (${ts.selection_px[0].toFixed(0)}, ${ts.selection_px[1].toFixed(0)}) · Leftmost Pawn Head`;
      const sub = "Archived RGB Only · No Depth · No Paired Motion · Unscored";
      const boxW = 342;
      const bx = Math.max(10, offX + 10);
      const by = Math.min(offY + dispH - 114, Math.max(offY + 72, cy + 56));
      ctx.save();
      ctx.strokeStyle = "#2dd4bf";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(cx - 11, cy + 11);
      ctx.lineTo(Math.min(bx + boxW - 24, cx - 18), by);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "rgba(15, 23, 42, 0.90)";
      ctx.fillRect(bx, by, boxW, 38);
      ctx.strokeStyle = "#14b8a6";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(bx, by, boxW, 38);
      ctx.fillStyle = "#5eead4";
      ctx.font = "bold 10.5px ui-monospace, monospace";
      ctx.fillText(label, bx + 8, by + 15);
      ctx.fillStyle = "#fde68a";
      ctx.font = "9.8px ui-monospace, monospace";
      ctx.fillText(sub, bx + 8, by + 30);
    } else if (mode === "agent_chess_piece") {
      const cands = ts.visible_candidates || [];
      for (const c of cands) {
        if (!Array.isArray(c.pixel_uv)) continue;
        const [cx, cy] = toCanvas(c.pixel_uv);
        const cls = String(c.classification || "");
        let color = "#94a3b8";
        if (c.selected) color = "#ed541a";
        else if (cls === "OCCUPIED_DARK") color = "#22c55e";
        else if (cls === "OCCLUDED_UNKNOWN") color = "#f59e0b";

        ctx.strokeStyle = color;
        ctx.lineWidth = c.selected ? 3.0 : 1.8;
        ctx.beginPath();
        ctx.arc(cx, cy, c.selected ? 21 : 15, 0, Math.PI * 2);
        ctx.stroke();

        const shortCls = cls
          .replace("EMPTY_CERTIFIED_DUAL_VIEW", "EMPTY")
          .replace("OCCUPIED_DARK", "DARK")
          .replace("OCCLUDED_UNKNOWN", "OCCLUDED")
          .replace("AMBIGUOUS_OR_SIDE_BLOCKED", "AMBIG");
        const tag = `${c.square}${c.selected ? "★" : ""} ${shortCls}`;
        const tagW = Math.max(58, tag.length * 6.2 + 8);
        // Stagger labels cleanly by square so adjacent B1/C1/D1/C2 never collide
        let tx = cx - tagW * 0.5;
        let ty = cy - 35;
        if (c.square === "B1") { tx = cx - tagW - 14; ty = cy + 6; }
        else if (c.square === "D1") { tx = cx + 18; ty = cy + 6; }
        else if (c.square === "C1") { tx = cx - tagW * 0.5; ty = cy + 24; }
        else if (c.square === "C2") { tx = cx - tagW * 0.5; ty = cy - 39; }
        ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
        ctx.fillRect(tx, ty, tagW, 16);
        ctx.fillStyle = c.selected ? "#fdba74" : "#f8fafc";
        ctx.font = "bold 10px ui-monospace, monospace";
        ctx.fillText(tag, tx + 4, ty + 11.5);
      }

      if (Array.isArray(ts.destination_pixel_uv) && ts.destination_square) {
        const [dx, dy] = toCanvas(ts.destination_pixel_uv);
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(dx, dy, 18, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // Live error HUD chip on camera frame
  if (sample && Number.isFinite(sample.tcp_error_3d_mm)) {
    const txt = `t=${sample.t_s.toFixed(2)}s · ${sample.phase} · FK err=${sample.tcp_error_3d_mm.toFixed(2)} mm`;
    ctx.fillStyle = "rgba(15, 23, 42, 0.8)";
    ctx.fillRect(10, 34, Math.min(w - 20, txt.length * 6.8 + 16), 20);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(txt, 17, 48);
  }
}

function syncVideoElementToFrame(videoEl, camMeta, frameInfo, forceSeek) {
  if (!videoEl || videoEl.hidden || !camMeta?.video_relpath || !frameInfo.available || frameInfo.gap) {
    if (videoEl && !videoEl.paused) videoEl.pause();
    return;
  }
  const fps = Number(camMeta.fps || 30.0);
  const targetVideoT = (Number(frameInfo.frame) + 0.5) / fps;
  const key = videoEl.id || videoEl.dataset.gridVideo || "main";
  const lastT = state.lastSeekVideoTs.get(key) ?? -1;
  if (forceSeek || !state.playing || Math.abs(videoEl.currentTime - targetVideoT) > 0.09) {
    if (videoEl.readyState >= 1 && Math.abs(lastT - targetVideoT) > 0.005) {
      try {
        videoEl.currentTime = Math.max(0, Math.min(videoEl.duration || targetVideoT, targetVideoT));
        state.lastSeekVideoTs.set(key, targetVideoT);
      } catch {
        // Ignore seek errors while metadata loads
      }
    }
  }
  if (!videoEl.paused) videoEl.pause();
}

function syncAllToTime(tSec, forceSeek = false) {
  const ep = state.episode;
  if (!ep) return;
  const clampedT = Math.max(0, Math.min(state.durationS, Number(tSec) || 0));
  state.currentTimeS = clampedT;
  dom.scrubSlider.value = String(clampedT);

  const tl = ep.timeline || [];
  const sIdx = nearestTimelineIndex(clampedT);
  const sample = sIdx >= 0 ? tl[sIdx] : null;

  // Clock & phase readouts
  dom.clockReadout.textContent = `${clampedT.toFixed(2)} s / ${state.durationS.toFixed(2)} s`;
  dom.phaseReadout.textContent = `phase: ${sample ? sample.phase : ep.outcome?.status || "none"}`;
  const hostNow = sample
    ? sample.host_monotonic_s
    : Number(ep.clock_alignment?.t0_host_monotonic_s || 0) + clampedT;
  dom.hostClockReadout.textContent = `host_s: ${hostNow.toFixed(3)}`;

  const stopSt = sample?.stop_state && sample.stop_state !== "none"
    ? sample.stop_state
    : ep.stop_state?.state || "unknown";
  dom.stopStateReadout.textContent = `stop: ${stopSt}`;
  dom.stopStateReadout.className = `stop-pill ${stopSt === "confirmed_stopped" ? "is-stopped" : stopSt === "unknown" ? "is-unknown" : ""}`;

  // Sync 3D Pendant twin
  if (state.stage3dReady && state.stage3d && sample) {
    if (Array.isArray(sample.measured_rad)) {
      state.stage3d.setActiveJoints(sample.measured_rad);
    }
    if (Array.isArray(sample.desired_rad)) {
      state.stage3d.setGhostJoints(sample.desired_rad, state.showGhost);
    }
    const err = Number(sample.tcp_error_3d_mm ?? 0);
    const alignRatio = Math.max(0, Math.min(1, 1 - err / 4.0));
    state.stage3d.setSafetyFeedback({
      planValid: ep.outcome?.status !== "refused",
      alignmentRatio: alignRatio,
    });
    dom.twinPoseChip.textContent =
      `Meas ${fmtVec(sample.measured_tcp_xyz_m, 3, "m")} · err ${fmtNum(sample.tcp_error_3d_mm, 2, "mm")}`;
  } else if (!sample) {
    dom.twinPoseChip.textContent = "TCP unobserved (0 telemetry samples)";
  }

  // Update live joint readout for pose matching
  const jtHost = document.getElementById("live-joints-table");
  if (jtHost && sample) {
    const rows = JOINT_NAMES.map((nm, j) => {
      const d = sample.desired_deg?.[j];
      const c = sample.command_deg?.[j];
      const m = sample.measured_deg?.[j];
      return `<tr><td>${nm}</td><td>${fmtNum(d, 1)}</td><td>${fmtNum(c, 1)}</td><td>${fmtNum(m, 1)}</td></tr>`;
    }).join("");
    jtHost.innerHTML =
      `<table class="cand-table"><thead><tr><th>Joint</th><th>Des</th><th>Cmd</th><th>Meas</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  // Sync cameras (single or 3-up)
  const cams = ep.cameras || {};
  if (state.camView === "grid3") {
    for (const cid of CAMERA_IDS) {
      const cm = cams[cid];
      const fi = nearestCameraFrameMeta(cm, clampedT);
      const vEl = dom.camGrid3.querySelector(`[data-grid-video="${cid}"]`);
      const mEl = dom.camGrid3.querySelector(`[data-grid-meta="${cid}"]`);
      syncVideoElementToFrame(vEl, cm, fi, forceSeek);
      mEl.textContent = fi.available
        ? fi.gap
          ? `GAP (${fi.skewMs?.toFixed(0)}ms)`
          : `#${fi.frame} (${fi.skewMs >= 0 ? "+" : ""}${fi.skewMs?.toFixed(1)}ms)`
        : "N/A";
    }
    dom.camSyncChip.textContent = "3-Up Multi-Camera Sync";
  } else {
    const cm = cams[state.camView];
    const fi = nearestCameraFrameMeta(cm, clampedT);
    syncVideoElementToFrame(dom.camVideoMain, cm, fi, forceSeek);
    if (!fi.available || fi.gap) {
      dom.camMissingOverlay.hidden = false;
      dom.camMissingTitle.textContent = !fi.available ? "Camera Stream Unavailable" : "Camera Frame Gap / Outside Coverage";
      dom.camMissingDetail.textContent = fi.reason || "No synchronized frame at this timestamp (not interpolated).";
      dom.camSyncChip.textContent = `${state.camView} · GAP / N/A`;
    } else {
      dom.camMissingOverlay.hidden = true;
      dom.camSyncChip.textContent = fi.snapshotOnly
        ? `Decision Snapshot #${fi.frame ?? 0} (static)`
        : `Frame #${fi.frame} · skew ${fi.skewMs >= 0 ? "+" : ""}${fi.skewMs.toFixed(1)} ms`;
    }

    const isObsEp = ep.proof_class === "offline_single_image_visual_selection";
    dom.camHudBadge.classList.toggle("is-bottom-offset", isObsEp);
    if (cm?.snapshot_only && fi.available) {
      dom.camHudBadge.hidden = false;
      dom.camHudBadge.textContent = isObsEp
        ? "ARCHIVED PHYSICAL RGB ONLY · CODEX SINGLE-IMAGE VISUAL SELECTION (NO MOTION / NO DEPTH)"
        : "DECISION-TIME CAMERA SNAPSHOT · MOTION IS OFFLINE SIMULATED";
    } else if (cm?.available && ep.proof_class?.startsWith("physical_")) {
      dom.camHudBadge.hidden = false;
      dom.camHudBadge.textContent = `PHYSICAL RECORDING · ${cm.label}${cm.oriented_180 ? " (180° upright)" : ""}`;
    } else {
      dom.camHudBadge.hidden = true;
    }

    dom.camHudBottom.innerHTML =
      `<span>${esc(cm?.label || state.camView)}</span>` +
      `<span>step=${sample ? sample.step : "—"} · ${fi.available && !fi.gap ? `f=${fi.frame}` : "NO FRAME"}</span>`;
    drawCameraOverlay(state.camView, cm, fi, sample);
  }

  // Highlight active primitive call
  const activePrimIdx = sample ? Number(sample.active_primitive_index ?? -1) : -1;
  dom.primitivesBody.querySelectorAll(".prim-row").forEach((el) => {
    const idx = Number(el.dataset.primIndex);
    const call = (ep.primitive_calls || [])[idx];
    const isAct =
      idx === activePrimIdx ||
      (call && clampedT >= Number(call.started_t_s || 0) - 0.02 && clampedT <= Number(call.ended_t_s || 0) + 0.02);
    el.classList.toggle("is-active", Boolean(isAct));
  });

  drawTelemetryChart(clampedT);
  updateShellDataAttrs();
}

function setCameraView(view, rebind = true) {
  state.camView = view;
  dom.camButtons.forEach((b) => b.classList.toggle("is-active", b.dataset.camView === view));
  const isGrid = view === "grid3";
  dom.camSingleWrap.hidden = isGrid;
  dom.camGrid3.hidden = !isGrid;
  if (rebind && state.episode) {
    bindMediaElements();
    syncAllToTime(state.currentTimeS, true);
  }
  updateShellDataAttrs();
}

function startPlayback() {
  if (!state.episode || state.durationS <= 0) return;
  if (state.currentTimeS >= state.durationS - 0.01) {
    state.currentTimeS = 0.0;
  }
  state.playing = true;
  state.lastRafMs = performance.now();
  dom.playBtn.textContent = "Pause";
  dom.playBtn.classList.add("is-playing");
  updateShellDataAttrs();
}

function pausePlayback() {
  state.playing = false;
  state.lastRafMs = null;
  dom.playBtn.textContent = "Play";
  dom.playBtn.classList.remove("is-playing");
  dom.camVideoMain.pause();
  dom.camGrid3.querySelectorAll("video").forEach((v) => v.pause());
  updateShellDataAttrs();
}

function tickPlayback(nowMs) {
  if (state.playing && state.episode && state.durationS > 0) {
    const dt = state.lastRafMs === null ? 0 : Math.min(0.1, (nowMs - state.lastRafMs) / 1000.0);
    state.lastRafMs = nowMs;
    const nextT = state.currentTimeS + dt * state.speed;
    if (nextT >= state.durationS) {
      syncAllToTime(state.durationS, true);
      pausePlayback();
    } else {
      syncAllToTime(nextT, false);
    }
  }
  requestAnimationFrame(tickPlayback);
}

function stepSample(delta) {
  pausePlayback();
  const tl = state.episode?.timeline || [];
  if (!tl.length) return;
  const cur = nearestTimelineIndex(state.currentTimeS);
  const next = Math.max(0, Math.min(tl.length - 1, cur + delta));
  syncAllToTime(tl[next].t_s, true);
}

function bindEvents() {
  dom.modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      state.filteredMode = tab.dataset.mode;
      dom.modeTabs.forEach((t) => {
        const on = t === tab;
        t.classList.toggle("is-active", on);
        t.setAttribute("aria-selected", String(on));
      });
      populateEpisodePicker();
      updateShellDataAttrs();
    });
  });

  dom.episodeSelect.addEventListener("change", () => {
    if (dom.episodeSelect.value) loadEpisode(dom.episodeSelect.value);
  });

  dom.camButtons.forEach((btn) => {
    btn.addEventListener("click", () => setCameraView(btn.dataset.camView, true));
  });

  dom.presetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      dom.presetButtons.forEach((b) => b.classList.toggle("is-active", b === btn));
      state.stage3d?.setCameraPreset(btn.getAttribute("data-3d-preset"), true);
    });
  });

  dom.toggleGhost.addEventListener("change", () => {
    state.showGhost = dom.toggleGhost.checked;
    if (!state.episode?.timeline?.length) configure3DSceneForEpisode();
    syncAllToTime(state.currentTimeS, false);
  });

  dom.playBtn.addEventListener("click", () => {
    if (state.playing) pausePlayback();
    else startPlayback();
  });
  dom.stepBackBtn.addEventListener("click", () => stepSample(-1));
  dom.stepFwdBtn.addEventListener("click", () => stepSample(1));
  dom.resetBtn.addEventListener("click", () => {
    pausePlayback();
    syncAllToTime(0.0, true);
  });

  dom.scrubSlider.addEventListener("input", () => {
    pausePlayback();
    syncAllToTime(Number(dom.scrubSlider.value), true);
  });

  dom.speedButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speed = Number(btn.dataset.speed) || 1.0;
      dom.speedButtons.forEach((b) => b.classList.toggle("is-active", b === btn));
      updateShellDataAttrs();
    });
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.target && ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      if (state.playing) pausePlayback();
      else startPlayback();
    } else if (ev.code === "ArrowRight") {
      ev.preventDefault();
      stepSample(1);
    } else if (ev.code === "ArrowLeft") {
      ev.preventDefault();
      stepSample(-1);
    }
  });

  window.addEventListener("resize", () => {
    if (state.episode) syncAllToTime(state.currentTimeS, false);
  });

  dom.camVideoMain.addEventListener("loadedmetadata", () => {
    syncAllToTime(state.currentTimeS, true);
  });
  dom.camImgMain.addEventListener("load", () => {
    syncAllToTime(state.currentTimeS, false);
  });
}

async function init() {
  bindEvents();
  const [bootResp, catResp] = await Promise.all([
    fetch("/api/targeting-replay/bootstrap", { cache: "no-store" }),
    fetch("/api/targeting-replay/catalog", { cache: "no-store" }),
  ]);
  if (!bootResp.ok || !catResp.ok) {
    dom.episodeTitle.textContent = "Failed to load read-only targeting replay catalog.";
    return;
  }
  state.bootstrap = await bootResp.json();
  const catData = await catResp.json();
  state.catalog = catData.catalog;
  state.scores = catData.scores;
  state.episodesList = state.catalog?.episodes || [];

  try {
    state.stage3d = new PendantStage3D({ canvas: dom.twinCanvas });
    await state.stage3d.load(state.bootstrap);
    // Defensive offline cleanup: ensure no static right_* arm or illustrative CAD piece groups are visible
    if (state.stage3d.workcellGroup) {
      for (const child of state.stage3d.workcellGroup.children) {
        const nm = String(child.name || "");
        if (nm.startsWith("right_") || /_(pawn|rook|knight|bishop|queen|king)_/i.test(nm)) {
          child.visible = false;
        }
      }
    }
    state.stage3d.setGizmoVisible(false);
    state.stage3d.setCameraPreset("hero", false);
    state.stage3dReady = true;
  } catch (err) {
    dom.twinPoseChip.textContent = `3D unavailable: ${err.message}`;
  }

  // Expose strictly read-only 3D kinematics verification hook for numerical base/TCP audits
  window.__targetingReplayDebug = {
    get3DKinematicsSnapshot() {
      const s = state.stage3d;
      if (!s || !s.activeRig || !s.ghostRig) return null;
      s.activeRig.root.updateMatrixWorld(true);
      s.ghostRig.root.updateMatrixWorld(true);
      const v3 = (g) => {
        const p = g.getWorldPosition(s.camera.position.clone());
        return [p.x, p.y, p.z];
      };
      const q4 = (g) => {
        const q = g.getWorldQuaternion(s.camera.quaternion.clone());
        return [q.w, q.x, q.y, q.z];
      };
      const activeBase = s.activeRig.groupsByName.get("left_base");
      const ghostBase = s.ghostRig.groupsByName.get("left_base");
      const aBasePos = activeBase ? v3(activeBase) : null;
      const gBasePos = ghostBase ? v3(ghostBase) : null;
      const aBaseQuat = activeBase ? q4(activeBase) : null;
      const gBaseQuat = ghostBase ? q4(ghostBase) : null;
      const aTcp = s.getActiveTcpWorldPosition();
      const gTcp = s.getGhostTcpWorldPosition();
      const baseOffsetMm = aBasePos && gBasePos
        ? Math.hypot(aBasePos[0] - gBasePos[0], aBasePos[1] - gBasePos[1], aBasePos[2] - gBasePos[2]) * 1000.0
        : null;
      const tcpDeltaMm = [
        (aTcp[0] - gTcp[0]) * 1000.0,
        (aTcp[1] - gTcp[1]) * 1000.0,
        (aTcp[2] - gTcp[2]) * 1000.0,
      ];
      const tcpDelta3dMm = Math.hypot(tcpDeltaMm[0], tcpDeltaMm[1], tcpDeltaMm[2]);
      const visibleWorkcell = [];
      if (s.workcellGroup) {
        for (const ch of s.workcellGroup.children) {
          if (ch.visible && ch.children.length > 0) {
            visibleWorkcell.push({ name: ch.name, meshCount: ch.children.length });
          }
        }
      }
      return {
        episode_id: state.episode?.episode_id || null,
        time_s: state.currentTimeS,
        active_base_xyz_m: aBasePos,
        ghost_base_xyz_m: gBasePos,
        active_base_quat_wxyz: aBaseQuat,
        ghost_base_quat_wxyz: gBaseQuat,
        base_offset_mm: baseOffsetMm,
        active_tcp_xyz_m: aTcp,
        ghost_tcp_xyz_m: gTcp,
        tcp_delta_signed_mm: tcpDeltaMm,
        tcp_delta_3d_mm: tcpDelta3dMm,
        ghost_visible_requested: Boolean(s.ghostVisibleRequested),
        visible_workcell_bodies_with_meshes: visibleWorkcell,
        replay_scene_filtering: s.manifest?.replay_scene_filtering || null,
      };
    },
    setIdenticalJointsForAudit(jointsRad) {
      const s = state.stage3d;
      if (!s) return null;
      s.setActiveJoints(jointsRad);
      s.setGhostJoints(jointsRad, true);
      return this.get3DKinematicsSnapshot();
    },
    syncToTimeForAudit(tSec) {
      pausePlayback();
      syncAllToTime(Number(tSec), true);
      return this.get3DKinematicsSnapshot();
    },
  };

  // Respect URL query params (?mode=...&episode=...&t=...) for deterministic screenshots/videos
  const qp = new URLSearchParams(window.location.search);
  const qMode = qp.get("mode");
  if (qMode && ["all", "pose_matching", "point_selection", "agent_chess_piece"].includes(qMode)) {
    state.filteredMode = qMode;
    dom.modeTabs.forEach((t) => {
      const on = t.dataset.mode === qMode;
      t.classList.toggle("is-active", on);
      t.setAttribute("aria-selected", String(on));
    });
  }

  populateEpisodePicker();
  const qEp = qp.get("episode");
  if (qEp && state.episodesList.some((e) => e.episode_id === qEp)) {
    dom.episodeSelect.value = qEp;
    await loadEpisode(qEp);
  }
  const qCam = qp.get("cam");
  if (qCam && [...CAMERA_IDS, "grid3"].includes(qCam)) {
    setCameraView(qCam, true);
  }
  const qT = qp.get("t");
  if (qT !== null && Number.isFinite(Number(qT))) {
    syncAllToTime(Number(qT), true);
  }

  requestAnimationFrame(tickPlayback);
}

init();
