import { PendantStage3D } from "./pendant3d.js";

const gatewayEntry = document.querySelector('meta[name="sim2claw-gateway-entry"]')?.content;

const SPEED_STEPS = [25, 50, 75, 100];
const POSE_TOLERANCE_RAD = 0.012;
const HAND_GUIDE_TOLERANCE_RAD = 0.095;
const HAND_GUIDE_DWELL_MS = 650;

const JOINT_LIMIT_MARGIN_FRAC = 0.05;
const LOW_CLEARANCE_WARN_MM = 20;
const WAYPOINTS_STORAGE_KEY = "sim2claw.pendant.waypoints.v1";
const GRID_CAMERA_IDS = ["logitech-overhead", "logitech-workspace", "d405-wrist"];

const JOINT_TO_BODY = [
  "left_shoulder",
  "left_upper_arm",
  "left_lower_arm",
  "left_wrist",
  "left_gripper",
  "left_moving_jaw_so101_v1",
];

const VIEW_LABELS = {
  hero: "View · Bench",
  overhead: "View · Overhead",
  side: "View · Side",
  tcp: "View · TCP",
  dome: "View · Dome",
};

const state = {
  bootstrap: null,
  stage: null,
  tab: "move", // Opens directly on real-workcell Move / Target Planner
  moveSpace: "cartesian",
  gizmoFrame: "world",
  stepMm: 10,
  approachMode: "preserve",
  hoverHeightM: 0.045,
  currentJoints: [0, 0, 0, 0, 0, 0],
  targetJoints: [0, 0, 0, 0, 0, 0],
  calIndex: 0,
  captured: [],
  speedPercent: 75,
  holdingMove: false,
  braked: false,
  teachActive: false,
  liveHardwareDetected: false,
  liveMirrorActive: false,
  liveSessionId: null,
  livePollTimer: null,
  livePollInFlight: false,
  liveTorqueExternal: false,
  liveSampleAgeSeconds: null,
  liveSampleFresh: false,
  livePoseSource: "",
  liveProjectionClamped: false,
  liveSnappedOnConnect: false,
  liveCameraInventory: [],
  pipOpen: false,
  pipSplit: true,
  pipLayout: "single", // "single" | "grid"
  pipCameraId: "logitech-overhead",
  handGuideAlignedSince: null,
  waypoints: [],
  selectedWaypoint: -1,
  inputEpoch: 0, gesture: null, sequence: 0,
  ikInFlight: false,
  queuedDeltaM: [0, 0, 0],
  planDebounceTimer: null,
  planRequestSeq: 0,
  lastPlan: {
    plan_sha256: null,
    ok: true,
    sync_route_ok: true,
    sync_route_error: null,
    reason: null,
    ik_residual_mm: 0,
    min_table_clearance_mm: null,
    min_housing_gap_mm: null,
    waypoints_xyz_m: [],
  },
  executionMode: "sim", // "sim" | "live"
  physicalExecuteEnabled: false,
  operatorAuthRequired: false,
  operatorModeConfigured: false,
  operatorUnlocked: false,
  operatorToken: null, // In-memory only; never persisted to localStorage
  liveDragArmed: false,
  holdingPhysicalDrag: false,
  liveDragTcpM: null,
  liveDragVersion: 0,
  liveDragRenewTarget: false,
  liveDragDirty: false,
  liveDragWristDelta: { pitch: 0, roll: 0 },
  liveDragInFlight: false,
  liveDragTimer: null,
  liveDragLastSendMs: 0,
  liveDragLastFeedbackMs: 0,
  holdingPhysicalExecute: false,
  execSessionId: null,
  execHeartbeatTimer: null,
  execPollTimer: null,
  execStatus: null,
  autoAdvanceTimer: null,
  toastTimer: null,
  log: [],
};

const el = {
  canvas: document.querySelector("#pendant-canvas"),
  toast: document.querySelector("#stage-toast"),
  authorityChip: document.querySelector("#authority-chip"),
  authorityLabel: document.querySelector("#authority-chip-label"),
  poseLegend: document.querySelector("#pose-legend"),
  poseLegendArm: document.querySelector("#pose-legend-arm"),
  poseLegendGhost: document.querySelector("#pose-legend-ghost"),
  moveTargetHelp: document.querySelector("#move-target-help"),
  topCamerasBtn: document.querySelector("#top-cameras-btn"),
  topCamerasLabel: document.querySelector("#top-cameras-label"),
  topViewBtn: document.querySelector("#top-view-btn"),
  topViewLabel: document.querySelector("#top-view-label"),
  visionAdaptChip: document.querySelector("#vision-adapt-chip"),
  visionAdaptLabel: document.querySelector("#vision-adapt-label"),
  estopBtn: document.querySelector("#estop-btn"),
  safetyWarningChip: document.querySelector("#safety-warning-chip"),
  pipCard: document.querySelector("#pip-card"),
  pipSingleWrap: document.querySelector("#pip-single-wrap"),
  pipGrid: document.querySelector("#pip-grid"),
  pipStream: document.querySelector("#pip-stream"),
  pipEmpty: document.querySelector("#pip-empty"),
  pipEmptyText: document.querySelector("#pip-empty-text"),
  pipCloseBtn: document.querySelector("#pip-close-btn"),
  pipDockToggle: document.querySelector("#pip-dock-toggle"),
  pipModeSingle: document.querySelector("#pip-mode-single"),
  pipModeGrid: document.querySelector("#pip-mode-grid"),
  pipFootNote: document.querySelector("#pip-foot-note"),
  calHeading: document.querySelector("#cal-heading"),
  calSubtitle: document.querySelector("#cal-subtitle"),
  calPoseMeta: document.querySelector("#cal-pose-meta"),
  calProgressFill: document.querySelector("#cal-progress-fill"),
  calSkipBtn: document.querySelector("#cal-skip-btn"),
  calHelpToggle: document.querySelector("#cal-help-toggle"),
  calHelpBox: document.querySelector("#cal-help-box"),
  calResetBtn: document.querySelector("#cal-reset-btn"),
  appearanceSelect: document.querySelector("#appearance-select"),
  holdMoveBtn: document.querySelector("#hold-move-btn"),
  holdMoveLabel: document.querySelector("#hold-move-label"),
  holdSweep: document.querySelector("#hold-sweep"),
  xyzTargetForm: document.querySelector("#xyz-target-form"),
  targetXInput: document.querySelector("#target-x-input"),
  targetYInput: document.querySelector("#target-y-input"),
  targetZInput: document.querySelector("#target-z-input"),
  targetPresetSelect: document.querySelector("#target-preset-select"),
  hoverHeightSelect: document.querySelector("#hover-height-select"),
  syncRouteBanner: document.querySelector("#sync-route-banner"),
  syncRouteStatus: document.querySelector("#sync-route-status"),
  syncRouteMetrics: document.querySelector("#sync-route-metrics"),
  syncRouteReason: document.querySelector("#sync-route-reason"),
  jointsSyncBanner: document.querySelector("#joints-sync-banner"),
  jointsSyncStatus: document.querySelector("#joints-sync-status"),
  jointsSyncMetrics: document.querySelector("#joints-sync-metrics"),
  jointsSyncReason: document.querySelector("#joints-sync-reason"),
  moveHoldBtn: document.querySelector("#move-hold-btn"),
  moveHoldLabel: document.querySelector("#move-hold-label"),
  moveHoldSweep: document.querySelector("#move-hold-sweep"),
  moveAlignBtn: document.querySelector("#move-align-btn"),
  liveExecDrawer: document.querySelector("#live-exec-drawer"),
  liveExecDisabledNote: document.querySelector("#live-exec-disabled-note"),
  operatorAuthBox: document.querySelector("#operator-auth-box"),
  operatorPasswordInput: document.querySelector("#operator-password-input"),
  operatorUnlockBtn: document.querySelector("#operator-unlock-btn"),
  operatorAuthError: document.querySelector("#operator-auth-error"),
  operatorUnlockedBar: document.querySelector("#operator-unlocked-bar"),
  operatorLockBtn: document.querySelector("#operator-lock-btn"),
  liveExecGates: document.querySelector("#live-exec-gates"),
  liveExecMirrorWarn: document.querySelector("#live-exec-mirror-warn"),
  liveExecConnectMirror: document.querySelector("#live-exec-connect-mirror"),
  liveExecCameraWarn: document.querySelector("#live-exec-camera-warn"),
  liveExecOpenCameras: document.querySelector("#live-exec-open-cameras"),
  chkWorkcellClear: document.querySelector("#chk-workcell-clear"),
  chkCutoffReady: document.querySelector("#chk-cutoff-ready"),
  chkLiveDragArm: document.querySelector("#chk-live-drag-arm"),
  liveDragArmedBanner: document.querySelector("#live-drag-armed-banner"),
  chkUseFf: document.querySelector("#chk-use-ff"),
  execTelemetryStrip: document.querySelector("#exec-telemetry-strip"),
  execTelemetryState: document.querySelector("#exec-telemetry-state"),
  execTelemetryMetrics: document.querySelector("#exec-telemetry-metrics"),
  execProgressFill: document.querySelector("#exec-progress-fill"),
  execTelemetryDetail: document.querySelector("#exec-telemetry-detail"),
  authorityNoticeHeading: document.querySelector("#authority-notice-heading"),
  moveCartesianBody: document.querySelector("#move-cartesian-body"),
  moveJointsBody: document.querySelector("#move-joints-body"),
  jointSliders: document.querySelector("#joint-sliders"),
  tcpX: document.querySelector("#tcp-x-val"),
  tcpY: document.querySelector("#tcp-y-val"),
  tcpZ: document.querySelector("#tcp-z-val"),
  gripperSlider: document.querySelector("#gripper-slider"),
  gripperPct: document.querySelector("#gripper-pct"),
  teachModeTag: document.querySelector("#teach-mode-tag"),
  teachSubtitle: document.querySelector("#teach-subtitle"),
  teachLiveMirrorBtn: document.querySelector("#teach-live-mirror-btn"),
  teachLiveMirrorLabel: document.querySelector("#teach-live-mirror-label"),
  waypointList: document.querySelector("#waypoint-list"),
  teachRecordBtn: document.querySelector("#teach-record-btn"),
  teachHoldBtn: document.querySelector("#teach-hold-btn"),
  teachHoldLabel: document.querySelector("#teach-hold-label"),
  homeStatusTag: document.querySelector("#home-status-tag"),
  homeTcp: document.querySelector("#home-tcp-val"),
  homeTargetTcp: document.querySelector("#home-target-tcp-val"),
  homeClearance: document.querySelector("#home-clearance-val"),
  homeHousing: document.querySelector("#home-housing-val"),
  homeCoverage: document.querySelector("#home-coverage-val"),
  homeAuthority: document.querySelector("#home-authority-val"),
  homeGotoHomeBtn: document.querySelector("#home-goto-home-btn"),
  homeLiveBenchBtn: document.querySelector("#home-live-bench-btn"),
  jointHudPopover: document.querySelector("#joint-hud-popover"),
  jointHudGrid: document.querySelector("#joint-hud-grid"),
  logPopover: document.querySelector("#log-popover"),
  activityLogList: document.querySelector("#activity-log-list"),
  alertsPopover: document.querySelector("#alerts-popover"),
  gatewayStatusCopy: document.querySelector("#gateway-status-copy"),
  btnJointsHud: document.querySelector("#btn-joints-hud"),
  btnCameraCycle: document.querySelector("#btn-camera-cycle"),
  btnPipCamera: document.querySelector("#btn-pip-camera"),
  btnBrake: document.querySelector("#btn-brake"),
  btnHomePose: document.querySelector("#btn-home-pose"),
  dockStatus: document.querySelector("#dock-status"),
  dockStatusText: document.querySelector("#dock-status-text"),
  dockTeachToggle: document.querySelector("#dock-teach-toggle"),
  dockSpeedBtn: document.querySelector("#dock-speed-btn"),
  dockSpeedText: document.querySelector("#dock-speed-text"),
  speedFill: document.querySelector("#speed-fill"),
  dockLogBtn: document.querySelector("#dock-log-btn"),
  dockAlertsBtn: document.querySelector("#dock-alerts-btn"),
};

function addLog(message) {
  const now = new Date();
  const stamp = now.toTimeString().slice(0, 8);
  state.log.unshift({ stamp, message });
  if (state.log.length > 28) state.log.pop();
  if (el.activityLogList) {
    el.activityLogList.replaceChildren(
      ...state.log.map((row) => {
        const li = document.createElement("li");
        const span = document.createElement("span");
        span.textContent = row.message;
        const time = document.createElement("time");
        time.textContent = row.stamp;
        li.append(span, time);
        return li;
      }),
    );
  }
}

function showToast(message) {
  if (!el.toast) return;
  el.toast.textContent = message;
  el.toast.hidden = false;
  if (state.toastTimer) window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => {
    el.toast.hidden = true;
  }, 2100);
}

function maxJointDelta(a, b) {
  let maxD = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i += 1) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxD) maxD = d;
  }
  return maxD;
}

function isAtTarget() {
  // Joint proximity during a live observation is too coarse for preview
  // completion. A 0.012 rad difference can hide several mm of tool travel.
  if (!state.liveMirrorActive && state.executionMode === "sim") {
    return !state.holdingMove && maxJointDelta(state.currentJoints, state.targetJoints) <= 1e-6;
  }
  const tol = state.liveMirrorActive && state.tab === "settings"
    ? HAND_GUIDE_TOLERANCE_RAD
    : POSE_TOLERANCE_RAD;
  return maxJointDelta(state.currentJoints, state.targetJoints) <= tol;
}

/** Exact browser mirror of sim2claw.physical_sim_replay.physical_values_to_sim
 * using recalibrated follower EEPROM bounds from /api/pendant/bootstrap. */
function physicalFollowerDegreesToSimRad(followerDegrees) {
  const jointsMeta = state.bootstrap?.joints || [];
  if (!Array.isArray(followerDegrees) || followerDegrees.length !== 6 || jointsMeta.length !== 6) {
    return null;
  }
  const out = [];
  let clamped = false;
  for (let i = 0; i < 6; i += 1) {
    const raw = Number(followerDegrees[i]);
    if (!Number.isFinite(raw)) return null;
    const { min_rad: lo, max_rad: hi } = jointsMeta[i];
    let rad;
    if (i < 5) {
      rad = (raw * Math.PI) / 180;
    } else {
      const pct = Math.max(0, Math.min(100, raw)) / 100;
      rad = lo + pct * (hi - lo);
    }
    if (rad < lo - 1e-4 || rad > hi + 1e-4) clamped = true;
    out.push(Math.max(lo, Math.min(hi, rad)));
  }
  state.liveProjectionClamped = clamped;
  return out;
}

function loadSavedWaypoints() {
  try {
    const raw = window.localStorage.getItem(WAYPOINTS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (row) => row && typeof row.name === "string" && Array.isArray(row.joints) && row.joints.length === 6,
    );
  } catch {
    return [];
  }
}

function persistWaypoints() {
  try {
    window.localStorage.setItem(WAYPOINTS_STORAGE_KEY, JSON.stringify(state.waypoints));
  } catch {
    // Ignore storage quota or private-mode restrictions
  }
}

function evaluateSafetyFeedback() {
  if (!state.bootstrap || !state.stage) return;
  const tcp = state.stage.getActiveTcpWorldPosition();
  const tableZ = Number(state.bootstrap.workcell?.table_top_z_m ?? state.bootstrap.calibration_dome?.table_z_m ?? 0.785);
  const tcpClrMm = (tcp[2] - tableZ) * 1000;
  const planClr = state.lastPlan?.min_table_clearance_mm;
  const clearanceMm = Number.isFinite(planClr) ? Math.min(tcpClrMm, planClr) : tcpClrMm;

  const nearLimitBodies = [];
  const nearLimitLabels = [];
  for (let i = 0; i < state.bootstrap.joints.length; i += 1) {
    const j = state.bootstrap.joints[i];
    const span = Math.max(1e-6, j.max_rad - j.min_rad);
    const margin = span * JOINT_LIMIT_MARGIN_FRAC;
    const q = state.currentJoints[i];
    if (q <= j.min_rad + margin || q >= j.max_rad - margin) {
      nearLimitBodies.push(JOINT_TO_BODY[i]);
      nearLimitLabels.push(j.label);
    }
  }

  const delta = maxJointDelta(state.currentJoints, state.targetJoints);
  const alignmentRatio = Math.max(0, Math.min(1, 1 - delta / 0.24));
  const planValid = Boolean(state.lastPlan?.ok !== false);
  state.stage.setSafetyFeedback({
    clearanceMm,
    nearLimitBodyNames: nearLimitBodies,
    alignmentRatio,
    planValid,
  });

  if (el.safetyWarningChip) {
    if (state.liveMirrorActive && state.liveProjectionClamped) {
      el.safetyWarningChip.textContent = "Live encoder outside twin EEPROM limits";
      el.safetyWarningChip.hidden = false;
    } else if (!planValid && !state.lastPlan.pending && !state.lastPlan.requested_tcp_xyz_m) {
      el.safetyWarningChip.textContent = "SyncRoute blocked target — inspect reason below";
      el.safetyWarningChip.hidden = false;
    } else if (clearanceMm < LOW_CLEARANCE_WARN_MM) {
      el.safetyWarningChip.textContent = `Low table clearance · ${Math.max(0, clearanceMm).toFixed(0)} mm`;
      el.safetyWarningChip.hidden = false;
    } else if (nearLimitLabels.length > 0) {
      el.safetyWarningChip.textContent = `Joint limit near · ${nearLimitLabels[0]}`;
      el.safetyWarningChip.hidden = false;
    } else {
      el.safetyWarningChip.hidden = true;
    }
  }
}

function renderSyncRouteBanners() {
  const plan = state.lastPlan || {};
  const ok = plan.ok === true && plan.trajectory_validated === true;
  const posture = plan.posture;
  const requested = plan.requested_tcp_xyz_m;
  const stage = state.stage;
  const active = state.holdingPhysicalDrag;
  const reasonText = active ? state.execStatus?.drag_block_reason : plan.constraint || plan.reason;
  const limited = active ? state.execStatus?.drag_target_clamped || state.execStatus?.drag_target_blocked
    : !plan.pending && (plan.limited || plan.ok === false || plan.ik_residual_mm > 1);
  const status = document.querySelector("#drag-message");
  const message = /pawn|mount|obstacle|clearance|table/i.test(reasonText || "")
    ? "Move away from the table" : /wrist/i.test(reasonText || "") ? "Wrist rotation limited"
    : /connection/i.test(reasonText || "") ? "Connection lost"
    : /reposition|session|duration/i.test(reasonText || "") ? "Reposition arm for more movement" : "At reach limit";
  status.textContent = limited ? message : active ? (state.execStatus?.state === "dragging" ? "Robot following" : "Waiting for robot")
    : state.holdingMove ? "Previewing" : plan.pending ? "Checking path…"
    : plan.ready_pose && ok ? "Ready posture checked" : posture?.limited ? "Limited movement" : isAtTarget() ? "Grab the orange handle"
    : ok ? "Path checked" : "Preview only";
  status.parentElement.classList.toggle("limited", Boolean(limited));
  const xyz = stage.getGhostTcpWorldPosition();
  const height = Math.round((xyz[2]-state.bootstrap.workcell.board_top_z_m)*1000);
  document.querySelector("#height-value").textContent = height + " mm high";
  document.querySelector("#ready-preview").hidden = !(posture?.limited && !isLiveExecutionActive() && !plan.ready_pose);
  document.querySelector("#mobility-readout").textContent = posture
    ? `Joint margin ${posture.joint_margin_deg}° · Minimum singular value ${posture.sigma_min_m_rad} m/rad · Local XYZ speed ${posture.local_mm_s_xyz.join(" / ")} mm/s · ${plan.duration_s?.toFixed(2)} s`
    : "No checked trajectory yet.";
  stage.showRequest(active ? state.execStatus?.requested_tcp_xyz_m : requested && plan.ik_residual_mm > 1 ? requested : null);
  const ikText = Number.isFinite(plan.ik_residual_mm) ? `IK ${plan.ik_residual_mm.toFixed(1)}` : "IK —";
  const clearText = Number.isFinite(plan.min_table_clearance_mm)
    ? `Clr ${plan.min_table_clearance_mm.toFixed(0)}`
    : "Clr —";
  const gapText = Number.isFinite(plan.min_housing_gap_mm)
    ? `Gap ${plan.min_housing_gap_mm.toFixed(0)} mm`
    : "mm";
  const metrics = [ikText, clearText, gapText].filter(Boolean).join(" · ");
  const reason = plan.reason || plan.sync_route_error || "";

  const applyBanner = (banner, statusEl, metricsEl, reasonEl) => {
    if (!banner) return;
    banner.classList.toggle("is-ok", ok);
    banner.classList.toggle("is-error", !ok);
    if (statusEl) statusEl.textContent = ok ? "Path checked" : plan.pending ? "Checking" : plan.reason ? "Blocked" : "Preview only";
    if (metricsEl) metricsEl.textContent = metrics;
    if (reasonEl) {
      reasonEl.textContent = reason;
      reasonEl.hidden = !reason || ok;
    }
  };

  applyBanner(el.syncRouteBanner, el.syncRouteStatus, el.syncRouteMetrics, el.syncRouteReason);
  applyBanner(el.jointsSyncBanner, el.jointsSyncStatus, el.jointsSyncMetrics, el.jointsSyncReason);

  if (el.homeStatusTag) {
    el.homeStatusTag.textContent = ok ? "Path checked" : "Preview only";
    el.homeStatusTag.classList.toggle("ok", ok);
  }
}

function renderLiveMirrorChrome() {
  const ageStr =
    state.liveSampleAgeSeconds !== null && Number.isFinite(state.liveSampleAgeSeconds)
      ? `${state.liveSampleAgeSeconds.toFixed(1)}s`
      : null;
  const stale = state.liveMirrorActive && !state.liveSampleFresh;

  if (el.authorityChip) {
    el.authorityChip.classList.toggle("is-live", state.liveMirrorActive && !state.liveTorqueExternal && !stale);
    el.authorityChip.classList.toggle("is-torque", state.liveMirrorActive && state.liveTorqueExternal && !stale);
    el.authorityChip.classList.toggle("is-stale", stale);
    el.authorityChip.classList.toggle("is-ready", !state.liveMirrorActive && state.liveHardwareDetected);
    el.authorityChip.setAttribute("aria-pressed", String(state.liveMirrorActive));
  }
  if (el.authorityLabel) {
    if (state.liveMirrorActive) {
      if (stale) {
        el.authorityLabel.textContent = "SO-101 · Live (Stale)";
      } else if (state.liveTorqueExternal) {
        el.authorityLabel.textContent = `Live · Torque ON (Ext)${ageStr ? ` · ${ageStr}` : ""}`;
      } else {
        el.authorityLabel.textContent = `Live · Torque Off${ageStr ? ` · ${ageStr}` : ""}`;
      }
    } else if (state.liveHardwareDetected) {
      el.authorityLabel.textContent = "SO-101 · Sim (Arm Ready)";
    } else {
      el.authorityLabel.textContent = "SO-101 · Simulation";
    }
  }
  if (el.poseLegend) {
    el.poseLegend.hidden = !(state.liveMirrorActive || isLiveExecutionActive());
    const poseLabel = state.holdingPhysicalDrag
      ? "Solid arm · measured pose (LIVE)"
      : stale
        ? "Solid arm · waiting for joint data"
        : "Solid arm · measured pose";
    if (el.poseLegendArm.textContent !== poseLabel) el.poseLegendArm.textContent = poseLabel;
    if (el.poseLegendGhost) {
      const ghostLabel = state.holdingPhysicalDrag
        ? "Ghost arm · live drag target"
        : "Ghost arm · preview target";
      if (el.poseLegendGhost.textContent !== ghostLabel) el.poseLegendGhost.textContent = ghostLabel;
    }
  }
  if (el.moveTargetHelp) {
    const help = state.holdingPhysicalDrag ? (state.execStatus?.state === "dragging" ? "Release to stop the robot." : "Keep holding. Wait for the ready signal before moving.")
      : isLiveDragArmed() ? "Live control armed. Hold the handle and wait for readiness."
      : state.stage?.planeMode === "height" ? "Drag the handle up or down to change height."
      : state.stage?.planeMode === "screen" ? "Drag parallel to the screen. Scroll over the handle to adjust height."
      : window.matchMedia("(pointer: coarse), (max-width: 760px)").matches
        ? "Drag the handle to move. Tap Height to lift or lower. Drag empty space to orbit."
      : "Drag the orange handle across the board. Scroll over it to lift or lower. Drag empty space to orbit.";
    if (el.moveTargetHelp.textContent !== help) el.moveTargetHelp.textContent = help;
  }
  if (el.topCamerasBtn) {
    el.topCamerasBtn.classList.toggle("is-active-toggle", state.pipOpen);
    el.topCamerasBtn.setAttribute("aria-pressed", String(state.pipOpen));
  }
  if (el.topCamerasLabel) {
    el.topCamerasLabel.textContent = state.pipOpen ? "Cameras On" : "Cameras";
  }
  if (el.teachLiveMirrorBtn) {
    el.teachLiveMirrorBtn.classList.toggle("is-live", state.liveMirrorActive);
    el.teachLiveMirrorBtn.setAttribute("aria-pressed", String(state.liveMirrorActive));
  }
  if (el.teachLiveMirrorLabel) {
    el.teachLiveMirrorLabel.textContent = state.liveMirrorActive
      ? "Live Mirror active (Read-Only) · Disconnect"
      : state.liveHardwareDetected
        ? "Connect Live Mirror (Read-Only)"
        : "Try Live Mirror (No SO-101 detected)";
  }
  if (el.teachModeTag) {
    el.teachModeTag.textContent = state.liveMirrorActive
      ? state.liveTorqueExternal
        ? "Live · Torque ON"
        : "Live · Torque Off"
      : state.teachActive
        ? "Freedrive active"
        : "Sim freedrive";
    el.teachModeTag.classList.toggle("ok", state.liveMirrorActive);
  }
  if (el.dockTeachToggle) {
    const active = state.liveMirrorActive;
    el.dockTeachToggle.classList.toggle("is-active", active);
    el.dockTeachToggle.setAttribute("aria-pressed", String(active));
  }
  if (el.homeAuthority) {
    el.homeAuthority.textContent = state.liveMirrorActive
      ? "Read-only mirror"
      : "Sim preview";
  }
}

function gripperRadToPct(rad) {
  const meta = state.bootstrap?.joints?.[5];
  if (!meta) return 32;
  const frac = (rad - meta.min_rad) / Math.max(1e-6, meta.max_rad - meta.min_rad);
  return Math.round(Math.max(0, Math.min(1, frac)) * 100);
}

function gripperPctToRad(pct) {
  const meta = state.bootstrap?.joints?.[5];
  if (!meta) return 0.35;
  const frac = Math.max(0, Math.min(100, Number(pct) || 0)) / 100;
  return meta.min_rad + frac * (meta.max_rad - meta.min_rad);
}

function syncVisualStage() {
  if (!state.stage) return;
  state.stage.setActiveJoints(state.currentJoints);
  const showGhost = !isAtTarget();
  state.stage.setGhostJoints(state.targetJoints, showGhost);
  if (!showGhost) {
    state.stage.setPlannedTrajectory([], true);
  }
  state.stage.setCalibrationCoverage(state.captured, state.calIndex);
  evaluateSafetyFeedback();
  renderSyncRouteBanners();
  renderTelemetryReadouts();
  renderLiveMirrorChrome();
  renderExecutionGateUI();
  renderStatusPill();
  renderCalibrationCard();
}

function isLiveExecutionActive() {
  const s = state.execStatus?.state;
  return Boolean(
    state.holdingPhysicalExecute
    || state.holdingPhysicalDrag
    || (s && ["arming", "moving", "holding", "dragging", "releasing"].includes(s))
  );
}

function cameraVisible() {
  if (!state.pipOpen) return false;
  const images = state.pipLayout === "grid" ? document.querySelectorAll("[data-grid-img]") : [el.pipStream];
  return Array.from(images).some(img => img?.getAttribute("src") && img.naturalWidth && img.getClientRects().length);
}

function cameraFailed() {
  if (!cameraVisible()) {
    state.stage?.cancelActiveDrag("camera_lost");
    stopHoldMove();
  }
  renderExecutionGateUI();
}

function canEnableLiveDragArm() {
  if (state.executionMode !== "live" || !state.physicalExecuteEnabled || state.braked) return false;
  if (state.operatorAuthRequired && !state.operatorUnlocked) return false;
  if (!state.liveMirrorActive || !state.liveSampleFresh || !cameraVisible() || state.liveProjectionClamped) return false;
  return Boolean(el.chkWorkcellClear?.checked && el.chkCutoffReady?.checked);
}

function isLiveDragArmed() {
  return Boolean(canEnableLiveDragArm() && state.liveDragArmed && el.chkLiveDragArm?.checked);
}

function canArmLiveExecute() {
  if (!state.physicalExecuteEnabled || state.braked) return false;
  if (state.operatorAuthRequired && !state.operatorUnlocked) return false;
  if (state.lastPlan?.ok === false || !state.lastPlan?.plan_sha256) return false;
  if (isAtTarget()) return false;
  if (!state.liveMirrorActive || !state.liveSampleFresh || !cameraVisible() || state.liveProjectionClamped) return false;
  return Boolean(el.chkWorkcellClear?.checked && el.chkCutoffReady?.checked);
}

function executeHeaders(withJson = true) {
  const headers = {};
  if (withJson) headers["Content-Type"] = "application/json";
  if (state.operatorToken) headers["X-Sim2Claw-Operator-Token"] = state.operatorToken;
  return headers;
}

function renderExecutionGateUI() {
  const isLive = state.executionMode === "live";
  const active = isLiveExecutionActive();
  const needsOperatorUnlock = state.operatorAuthRequired && state.operatorModeConfigured && !state.operatorUnlocked;
  const dragAllowed = canEnableLiveDragArm();
  if (!dragAllowed && state.liveDragArmed && !state.holdingPhysicalDrag) {
    state.liveDragArmed = false;
    if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
  }
  const dragArmed = isLiveDragArmed();

  state.stage?.setGizmoLiveArmed(dragArmed, state.holdingPhysicalDrag);

  document.querySelectorAll("[data-exec-mode]").forEach((btn) => {
    const selected = btn.dataset.execMode === state.executionMode;
    btn.classList.toggle("is-active", selected);
    btn.setAttribute("aria-selected", String(selected));
  });
  if (el.estopBtn) {
    el.estopBtn.hidden = !(isLive || active);
  }
  if (el.liveExecDrawer) {
    el.liveExecDrawer.hidden = !isLive;
  }
  if (el.operatorAuthBox) {
    el.operatorAuthBox.hidden = !needsOperatorUnlock;
  }
  if (el.operatorUnlockedBar) {
    el.operatorUnlockedBar.hidden = !(state.operatorAuthRequired && state.operatorUnlocked);
  }
  if (el.liveExecDisabledNote) {
    el.liveExecDisabledNote.hidden = state.physicalExecuteEnabled || needsOperatorUnlock;
  }
  if (el.liveExecGates) {
    el.liveExecGates.hidden = !state.physicalExecuteEnabled;
  }
  if (el.liveExecMirrorWarn) {
    el.liveExecMirrorWarn.hidden = !state.physicalExecuteEnabled || (state.liveMirrorActive && state.liveSampleFresh);
  }
  if (el.liveExecCameraWarn) {
    el.liveExecCameraWarn.hidden = !state.physicalExecuteEnabled || cameraVisible();
  }
  if (el.chkLiveDragArm) {
    el.chkLiveDragArm.disabled = !dragAllowed && !state.holdingPhysicalDrag;
    if (!dragAllowed && !state.holdingPhysicalDrag) el.chkLiveDragArm.checked = false;
  }
  if (el.liveDragArmedBanner) {
    el.liveDragArmedBanner.hidden = !dragArmed;
  }
  if (el.authorityNoticeHeading) {
    el.authorityNoticeHeading.textContent = state.physicalExecuteEnabled
      ? "Stage 2 · Opt-in gated physical execution & live drag available"
      : "Stage 1 · Read-only live twin & SyncRoute planner";
  }

  const es = state.execStatus;
  if (el.execTelemetryStrip) {
    const showTelemetry = Boolean(es && es.state && es.state !== "disabled" && es.state !== "idle");
    el.execTelemetryStrip.hidden = !showTelemetry;
    if (showTelemetry) {
      const st = es.state;
      const pct = st === "dragging"
        ? 100
        : Math.round(Math.max(0, Math.min(1, Number(es.progress) || 0)) * 100);
      const err = Number(es.max_tracking_error_deg || 0).toFixed(1);
      const ffTag = es.feedforward_active ? "FF ON" : "FF OFF";
      el.execTelemetryStrip.classList.toggle("is-error", st === "error" || st === "aborted" || Boolean(es.drag_target_blocked));
      el.execTelemetryStrip.classList.toggle("is-done", (st === "completed" || st === "stopped") && es.release_verified === true);
      const labels = {
        arming: "Arming servos…",
        moving: "Moving (LIVE)",
        dragging: es.drag_target_blocked || es.drag_target_clamped ? "Live drag · Motion limited" : "Live dragging",
        holding: "Settling at target",
        releasing: "Releasing torque…",
        completed: es.release_verified ? "Completed · Torque OFF verified" : "Completed · Check torque!",
        stopped: es.release_verified ? "Stopped (deadman) · Torque OFF verified" : "Stopped · Check torque!",
        aborted: es.release_verified ? "Aborted · Torque OFF verified" : "Aborted · Check torque!",
        error: "Execution error",
      };
      if (el.execTelemetryState) el.execTelemetryState.textContent = labels[st] || st;
      if (el.execTelemetryMetrics) {
        el.execTelemetryMetrics.textContent = st === "dragging"
          ? `step ${es.step_index || 0} · err ${err}° · ${ffTag}`
          : `${pct}% · err ${err}° · ${ffTag}`;
      }
      if (el.execProgressFill) el.execProgressFill.style.width = `${pct}%`;
      const detail = es.error
        || (es.drag_target_blocked || es.drag_target_clamped ? es.drag_block_reason : "")
        || (es.stop_reason && st !== "completed" ? `Reason: ${es.stop_reason}` : "");
      if (el.execTelemetryDetail) {
        el.execTelemetryDetail.textContent = detail;
        el.execTelemetryDetail.hidden = !detail;
      }
    }
  }
}

function syncXyzInputsFromGhost() {
  if (!state.stage) return;
  const targetTcp = state.stage.getGhostTcpWorldPosition();
  const activeEl = document.activeElement;
  if (el.targetXInput && activeEl !== el.targetXInput) {
    el.targetXInput.value = (targetTcp[0] * 1000).toFixed(1);
  }
  if (el.targetYInput && activeEl !== el.targetYInput) {
    el.targetYInput.value = (targetTcp[1] * 1000).toFixed(1);
  }
  if (el.targetZInput && activeEl !== el.targetZInput) {
    el.targetZInput.value = (targetTcp[2] * 1000).toFixed(1);
  }
}

function renderTelemetryReadouts() {
  if (!state.bootstrap || !state.stage) return;
  const actualTcp = state.stage.getActiveTcpWorldPosition();
  const ghostTcp = state.stage.getGhostTcpWorldPosition();
  const atPose = isAtTarget();

  const fmtAxis = (idx) => {
    const a = (actualTcp[idx] * 1000).toFixed(1);
    if (atPose) return `${a} mm`;
    const t = (ghostTcp[idx] * 1000).toFixed(1);
    return `${a} → ${t} mm`;
  };
  if (el.tcpX) el.tcpX.textContent = fmtAxis(0);
  if (el.tcpY) el.tcpY.textContent = fmtAxis(1);
  if (el.tcpZ) el.tcpZ.textContent = fmtAxis(2);

  syncXyzInputsFromGhost();

  if (el.homeTcp) {
    el.homeTcp.textContent = `${Math.round(actualTcp[0] * 1000)}, ${Math.round(actualTcp[1] * 1000)}, ${Math.round(actualTcp[2] * 1000)}`;
  }
  if (el.homeTargetTcp) {
    el.homeTargetTcp.textContent = `${Math.round(ghostTcp[0] * 1000)}, ${Math.round(ghostTcp[1] * 1000)}, ${Math.round(ghostTcp[2] * 1000)}`;
  }

  const planClr = state.lastPlan?.min_table_clearance_mm;
  const tableZ = Number(state.bootstrap.workcell?.table_top_z_m ?? 0.785);
  const clrMm = Number.isFinite(planClr) ? planClr : (actualTcp[2] - tableZ) * 1000;
  if (el.homeClearance) el.homeClearance.textContent = `${Math.max(0, clrMm).toFixed(0)} mm`;

  const hGap = state.lastPlan?.min_housing_gap_mm;
  if (el.homeHousing) {
    el.homeHousing.textContent = Number.isFinite(hGap) ? `${hGap.toFixed(1)} mm` : "—";
  }

  const capturedCount = state.captured.filter(Boolean).length;
  const total = state.bootstrap.calibration_poses.length;
  if (el.homeCoverage) el.homeCoverage.textContent = `${capturedCount} / ${total}`;

  const gPct = gripperRadToPct(state.targetJoints[5]);
  if (el.gripperSlider && document.activeElement !== el.gripperSlider) {
    el.gripperSlider.value = String(gPct);
  }
  if (el.gripperPct) el.gripperPct.textContent = `${gPct}%`;

  if (el.jointHudGrid && !el.jointHudPopover.hidden) {
    el.jointHudGrid.replaceChildren(
      ...state.bootstrap.joints.map((j, i) => {
        const cell = document.createElement("div");
        cell.className = "joint-hud-cell";
        const span = document.createElement("span");
        span.textContent = j.label;
        const b = document.createElement("b");
        b.textContent = `${((state.currentJoints[i] * 180) / Math.PI).toFixed(1)}°`;
        cell.append(span, b);
        return cell;
      }),
    );
  }

  if (el.jointSliders) {
    el.jointSliders.querySelectorAll("input[data-joint-idx]").forEach((input) => {
      const idx = Number(input.dataset.jointIdx);
      const deg = (state.targetJoints[idx] * 180) / Math.PI;
      if (document.activeElement !== input) input.value = deg.toFixed(1);
      const readout = input.closest(".joint-slider-row")?.querySelector("b");
      if (readout) readout.textContent = `${deg.toFixed(1)}°`;
    });
  }
}

function renderStatusPill() {
  const atPose = isAtTarget();
  const checking = state.lastPlan?.pending;
  const planBlocked = state.lastPlan?.ok === false;
  const liveExecActive = isLiveExecutionActive();
  el.dockStatus.className = "dock-status";
  if (state.braked) {
    el.dockStatus.classList.add("is-braked");
    el.dockStatusText.textContent = "Braked";
  } else if (liveExecActive) {
    el.dockStatus.classList.add("is-moving");
    el.dockStatusText.textContent = state.execStatus?.state === "arming" ? "Waiting for robot" : "Live · " + (state.execStatus?.state || "Starting");
  } else if (state.holdingMove && !atPose) {
    el.dockStatus.classList.add("is-moving");
    el.dockStatusText.textContent = "Previewing";
  } else if (state.liveMirrorActive) {
    el.dockStatus.classList.add("is-at-pose");
    el.dockStatusText.textContent = planBlocked ? "Live · Blocked" : "Live Mirror";
  } else if (checking) {
    el.dockStatusText.textContent = "Checking path…";
  } else if (planBlocked) {
    el.dockStatus.classList.add("is-braked");
    el.dockStatusText.textContent = "Blocked";
  } else if (state.tab === "settings" && state.captured[state.calIndex] && atPose) {
    el.dockStatus.classList.add("is-at-pose");
    el.dockStatusText.textContent = "At pose";
  } else {
    el.dockStatusText.textContent = atPose ? "Ready" : "Target ready";
  }

  if (el.moveHoldBtn) {
    const isLiveMode = state.executionMode === "live";
    const dragArmed = isLiveDragArmed();
    el.moveHoldBtn.classList.toggle("is-live-armed", isLiveMode && !planBlocked && !atPose && !dragArmed);
    if (isLiveMode) {
      const armedReady = canArmLiveExecute();
      el.moveHoldBtn.disabled = dragArmed || (!armedReady && !state.holdingPhysicalExecute);
      el.moveHoldBtn.classList.toggle("is-at-pose", atPose && !state.holdingPhysicalExecute && !dragArmed);
      el.moveHoldBtn.classList.toggle("is-holding", state.holdingPhysicalExecute || state.holdingPhysicalDrag);
      if (state.holdingPhysicalDrag) {
        el.moveHoldLabel.textContent = "Dragging · LIVE";
      } else if (dragArmed) {
        el.moveHoldLabel.textContent = "Drag 3D gizmo";
      } else if (state.holdingPhysicalExecute) {
        el.moveHoldLabel.textContent = "Holding · LIVE";
      } else if (state.operatorAuthRequired && state.operatorModeConfigured && !state.operatorUnlocked) {
        el.moveHoldLabel.textContent = "Unlock operator";
      } else if (!state.physicalExecuteEnabled) {
        el.moveHoldLabel.textContent = "Server disabled";
      } else if (planBlocked) {
        el.moveHoldLabel.textContent = checking ? "Checking…" : "Blocked";
      } else if (atPose) {
        el.moveHoldLabel.textContent = state.execStatus?.target_reached && state.execStatus?.motion_sha256 === state.lastPlan?.motion_sha256 ? "Verified at target" : "Aligned";
      } else if (!state.liveMirrorActive || !state.liveSampleFresh) {
        el.moveHoldLabel.textContent = "Connect Live first";
      } else if (!el.chkWorkcellClear?.checked || !el.chkCutoffReady?.checked) {
        el.moveHoldLabel.textContent = "Confirm gates";
      } else {
        el.moveHoldLabel.textContent = "Hold to Execute";
      }
    } else {
      const disabled = state.liveMirrorActive || planBlocked || atPose;
      el.moveHoldBtn.disabled = disabled;
      el.moveHoldBtn.classList.toggle("is-at-pose", atPose && !state.liveMirrorActive);
      el.moveHoldBtn.classList.toggle("is-holding", state.holdingMove && !atPose);
      if (state.liveMirrorActive) {
        el.moveHoldLabel.textContent = "Turn off mirror to preview";
      } else if (planBlocked) {
        el.moveHoldLabel.textContent = checking ? "Checking…" : "Blocked";
      } else {
        const miss = state.lastPlan?.ik_residual_mm;
        el.moveHoldLabel.textContent = !atPose ? "Hold to preview"
          : miss > 3 ? `Preview · ${miss.toFixed(1)} mm off` : "✓ At target";
      }
    }
  }
  if (el.teachHoldBtn) {
    const canMove = state.selectedWaypoint >= 0 && !atPose && !planBlocked && !state.liveMirrorActive;
    el.teachHoldBtn.disabled = !canMove;
    el.teachHoldBtn.classList.toggle("is-at-pose", state.selectedWaypoint >= 0 && atPose);
    el.teachHoldLabel.textContent = state.liveMirrorActive
      ? "Live read-only"
      : canMove
        ? "Hold to preview"
        : state.selectedWaypoint >= 0 && atPose
          ? "✓ At pose"
          : planBlocked
            ? "Blocked"
            : "Select pose";
  }
}

function renderCalibrationCard() {
  if (!state.bootstrap) return;
  const poses = state.bootstrap.calibration_poses;
  const total = poses.length;
  const pose = poses[state.calIndex];
  const capturedCount = state.captured.filter(Boolean).length;
  const allDone = capturedCount === total && isAtTarget();

  if (allDone) {
    el.calHeading.textContent = `Calibration preview (${total} of ${total})`;
    el.calSubtitle.textContent = "All six dome viewpoints reached in MuJoCo simulation preview.";
    el.calPoseMeta.textContent = "Full hemisphere coverage · physical_authority: false";
    el.calProgressFill.style.width = "100%";
    el.calSkipBtn.textContent = "Restart";
    el.holdMoveBtn.classList.remove("is-holding");
    el.holdMoveBtn.classList.add("is-at-pose");
    el.holdMoveLabel.textContent = "✓ Complete";
    el.holdSweep.style.width = "0%";
    return;
  }

  el.calHeading.textContent = `Move to pose (${pose.index} of ${total})`;
  el.calSubtitle.textContent = state.liveMirrorActive
    ? "Hand-guide the torque-off arm into the ghost pose until it locks green."
    : "Simulation viewpoint preview over the calibration dome.";
  el.calPoseMeta.textContent = `${pose.title} · ${pose.detail}`;
  const pct = (capturedCount / total) * 100;
  el.calProgressFill.style.width = `${pct.toFixed(1)}%`;
  el.calSkipBtn.textContent = "Skip";

  const atPose = isAtTarget();
  el.holdMoveBtn.classList.toggle("is-at-pose", atPose);
  el.holdMoveBtn.classList.toggle("is-holding", state.holdingMove && !atPose);
  if (state.liveMirrorActive) {
    el.holdMoveLabel.textContent = atPose ? "✓ At pose" : "Capture pose";
  } else {
    el.holdMoveLabel.textContent = atPose ? "✓ At pose" : "Hold to preview";
  }
  if (atPose) el.holdSweep.style.width = "0%";
}

function selectCalibrationPose(index, { announce = false } = {}) {
  if (!state.bootstrap) return;
  const poses = state.bootstrap.calibration_poses;
  state.calIndex = ((index % poses.length) + poses.length) % poses.length;
  state.targetJoints = [...poses[state.calIndex].joints_rad];
  if (announce) addLog(`Queued dome pose ${state.calIndex + 1}/${poses.length}: ${poses[state.calIndex].title}`);
  syncVisualStage();
  schedulePlanValidation();
}

function setActiveTab(tab) {
  if (tab !== "move" && (state.holdingPhysicalDrag || state.holdingPhysicalExecute || state.liveDragArmed)) {
    state.stage?.cancelActiveDrag("tab_changed");
    state.liveDragArmed = false;
    if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
    stopHoldMove();
  }
  state.stage?.cancelActiveDrag("tab_changed");
  state.stage?.setGizmoVisible(tab === "move" || tab === "teach");
  state.tab = tab;
  document.querySelectorAll(".dock-tab").forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".card-pane").forEach((pane) => {
    pane.hidden = pane.dataset.pane !== tab;
  });
  // Show the synthetic calibration dome ONLY on the Dome/Settings preview tab!
  state.stage?.setDomeVisible(tab === "settings");
  if (tab === "settings" && state.bootstrap) {
    state.targetJoints = [...state.bootstrap.calibration_poses[state.calIndex].joints_rad];
    schedulePlanValidation();
  }
  syncVisualStage();
}

function populateTargetPresets() {
  if (!el.targetPresetSelect || !state.bootstrap?.workcell) return;
  const presets = state.bootstrap.workcell.presets || [];
  const squares = Object.keys(state.bootstrap.workcell.board_squares || {});
  const frag = document.createDocumentFragment();
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "Jump to preset / square…";
  frag.append(placeholder);

  const presetGroup = document.createElement("optgroup");
  presetGroup.label = "Workcell Presets";
  for (const p of presets) {
    const opt = document.createElement("option");
    opt.value = `preset:${p.id}`;
    opt.textContent = p.label;
    presetGroup.append(opt);
  }
  frag.append(presetGroup);

  const sqGroup = document.createElement("optgroup");
  sqGroup.label = "Chessboard Squares (at hover Z)";
  for (const sq of ["c1", "c2", "d4", "e4", "e5", "d5", "a1", "h8", ...squares.filter((s) => !["c1", "c2", "d4", "e4", "e5", "d5", "a1", "h8"].includes(s))]) {
    if (!state.bootstrap.workcell.board_squares[sq]) continue;
    const opt = document.createElement("option");
    opt.value = `square:${sq}`;
    opt.textContent = `Square ${sq.toUpperCase()}`;
    sqGroup.append(opt);
  }
  frag.append(sqGroup);
  el.targetPresetSelect.replaceChildren(frag);
}

function updateJogButtonLabels() {
  document.querySelectorAll("[data-jog-axis]").forEach((btn) => {
    const sign = Number(btn.dataset.jogSign) || 1;
    btn.textContent = `${sign < 0 ? "−" : "+"}${state.stepMm}`;
  });
}

function buildJointSliders() {
  if (!state.bootstrap || !el.jointSliders) return;
  el.jointSliders.replaceChildren(
    ...state.bootstrap.joints.map((j) => {
      const row = document.createElement("label");
      row.className = "joint-slider-row";
      const head = document.createElement("div");
      head.className = "joint-slider-head";
      const span = document.createElement("span");
      span.textContent = `${j.label} (${j.min_deg.toFixed(0)}°..${j.max_deg.toFixed(0)}°)`;
      const val = document.createElement("b");
      val.textContent = `${j.home_deg.toFixed(1)}°`;
      head.append(span, val);

      const input = document.createElement("input");
      input.type = "range";
      input.min = String(j.min_deg);
      input.max = String(j.max_deg);
      input.step = "0.5";
      input.value = String(j.home_deg);
      input.dataset.jointIdx = String(j.index);
      input.addEventListener("input", () => {
        if (state.braked) {
          showToast("Release brake before moving");
          return;
        }
        const rad = (Number(input.value) * Math.PI) / 180;
        state.targetJoints[j.index] = Math.max(j.min_rad, Math.min(j.max_rad, rad));
        syncVisualStage();
        schedulePlanValidation();
      });
      row.append(head, input);
      return row;
    }),
  );
}

function renderWaypoints() {
  if (!el.waypointList) return;
  if (!state.waypoints.length) {
    const empty = document.createElement("p");
    empty.className = "waypoint-empty";
    empty.textContent = "No poses recorded yet. Press Record pose to capture the current arm configuration.";
    el.waypointList.replaceChildren(empty);
    return;
  }
  el.waypointList.replaceChildren(
    ...state.waypoints.map((wp, idx) => {
      const wrap = document.createElement("div");
      wrap.className = "waypoint-row";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `waypoint-item${idx === state.selectedWaypoint ? " is-selected" : ""}`;
      const label = document.createElement("span");
      label.textContent = wp.name;
      const meta = document.createElement("small");
      meta.textContent = wp.tcpSummary;
      btn.append(label, meta);
      btn.addEventListener("click", () => {
        state.selectedWaypoint = idx;
        state.targetJoints = [...wp.joints];
        renderWaypoints();
        syncVisualStage();
        schedulePlanValidation();
      });

      const del = document.createElement("button");
      del.type = "button";
      del.className = "waypoint-del";
      del.title = "Delete waypoint";
      del.setAttribute("aria-label", `Delete ${wp.name}`);
      del.textContent = "×";
      del.addEventListener("click", () => {
        state.waypoints.splice(idx, 1);
        if (state.selectedWaypoint === idx) state.selectedWaypoint = -1;
        else if (state.selectedWaypoint > idx) state.selectedWaypoint -= 1;
        persistWaypoints();
        renderWaypoints();
        renderStatusPill();
      });

      wrap.append(btn, del);
      return wrap;
    }),
  );
}

function applyPlanResponse(plan) {
  if (isLiveExecutionActive()) return;
  state.lastPlan = plan;
  if (state.dragConstraint && plan.requested_tcp_xyz_m) Object.assign(plan, state.dragConstraint);
  if (plan.target && Array.isArray(plan.target.joints_rad)) {
    state.targetJoints = [...plan.target.joints_rad];
  }
  const showPath = !isAtTarget() && Array.isArray(plan.waypoints_xyz_m) && plan.waypoints_xyz_m.length >= 2;
  state.stage?.setPlannedTrajectory(showPath ? plan.waypoints_xyz_m : [], Boolean(plan.ok));
  syncVisualStage();
}

async function runPlanRequest(body) {
  if (isLiveExecutionActive()) return;
  clearTimeout(state.planDebounceTimer);
  const seq = ++state.planRequestSeq;
  state.inputEpoch++;
  state.queuedDeltaM = [0,0,0];
  state.lastPlan = {pending:true, ok:false, requested_tcp_xyz_m:body.requested_tcp_xyz_m,
                    ik_residual_mm:state.lastPlan.ik_residual_mm};
  syncVisualStage();
  body.speed_percent = state.speedPercent;
  body.use_feedforward = Boolean(el.chkUseFf?.checked);
  try {
    const res = await fetch("/api/pendant/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const plan = await res.json();
    if (!res.ok) throw new Error(plan.error || "Connection lost");
    if (seq !== state.planRequestSeq) return;
    applyPlanResponse(plan);
  } catch {
    if (seq === state.planRequestSeq) {
      state.lastPlan = {ok:false, reason:"Connection lost or no checked path"};
      syncVisualStage();
    }
  }
}

function schedulePlanValidation(requested = null) {
  if (isLiveExecutionActive()) return;
  state.planRequestSeq++;
  if (!requested) {
    state.dragConstraint = null;
    state.inputEpoch++;
    state.queuedDeltaM = [0,0,0];
  }
  state.lastPlan = {ok:false, pending:true, requested_tcp_xyz_m:requested,
                    ik_residual_mm:requested ? state.lastPlan.ik_residual_mm : undefined};
  syncVisualStage();
  if (state.planDebounceTimer) window.clearTimeout(state.planDebounceTimer);
  state.planDebounceTimer = window.setTimeout(() => {
    void runPlanRequest({
      start_joints_rad: state.currentJoints,
      target_joints_rad: state.targetJoints,
      requested_tcp_xyz_m: requested,
    });
  }, 80);
}

async function planToWorldXyz(targetXyzM, { announce = null } = {}) {
  if (!state.bootstrap || state.holdingMove || isLiveExecutionActive()) return;
  state.dragConstraint = null;
  await runPlanRequest({
    start_joints_rad: state.currentJoints,
    target_tcp_xyz_m: targetXyzM,
    approach_mode: state.approachMode,
    wrist_roll_rad: state.targetJoints[4],
    gripper_rad: state.targetJoints[5],
  });
  if (announce) {
    addLog(`${announce} (${state.lastPlan.ok ? "SyncRoute PASS" : "BLOCKED"})`);
    showToast(
      state.lastPlan.ok
        ? `${announce} · SyncRoute Pass`
        : `${announce} · Blocked by SyncRoute`,
    );
  }
}

async function requestIkDelta(deltaM, { frame = "world", drag = false } = {}) {
  if (state.holdingMove || isLiveExecutionActive() || state.braked || Math.hypot(...deltaM) + Math.hypot(...state.queuedDeltaM) <= .0001) return;
  clearTimeout(state.planDebounceTimer);
  state.planRequestSeq++;
  state.lastPlan = {pending:true, ok:false};
  const epoch = state.inputEpoch;
  state.inputTime = performance.now();
  // Break long, coalesced preview input into local projections. Discard the
  // remainder on contact or a new pointer event, including a reversal.
  const origin = state.stage.getGhostTcpWorldPosition();
  if (frame === "world") state.stage.showRequest(origin.map((x,i)=>x+deltaM[i]));
  // Consume displacement since the last submission once. Never queue pointer events.
  if (drag && state.queuedDeltaM.some((x,i) => x * deltaM[i] < 0)) state.queuedDeltaM = [0,0,0];
  state.queuedDeltaM[0] += deltaM[0];
  state.queuedDeltaM[1] += deltaM[1];
  state.queuedDeltaM[2] += deltaM[2];
  if (state.ikInFlight) return;
  state.ikInFlight = true;
  let refinements = 0;
  try {
    while (
      Math.hypot(state.queuedDeltaM[0], state.queuedDeltaM[1], state.queuedDeltaM[2]) > 1e-4
    ) {
      const step = [...state.queuedDeltaM];
      state.queuedDeltaM = [0, 0, 0];
      const seed = state.targetJoints;
      const inputTime = state.inputTime;
      const sent = performance.now();
      const res = await fetch("/api/pendant/ik", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          current_joints_rad: seed, drag,
          delta_xyz_m: step,
          frame,
          approach_mode: state.approachMode,
        }),
      });
      if (!res.ok) throw new Error("Drag unavailable");
      const payload = await res.json();
      if (epoch !== state.inputEpoch) return;
      if (!payload.ok || !Array.isArray(payload.joints_rad)) throw new Error("Invalid pose");
      state.targetJoints = [...payload.joints_rad];
      if (drag && frame === "world" && !payload.limited && !payload.blocked &&
          payload.ik_residual_mm > 1 && Math.hypot(...state.queuedDeltaM) < .0001 &&
          ++refinements <= 12) {
        state.queuedDeltaM = payload.requested_tcp_xyz_m.map((v,i) => v-payload.tcp_xyz_m[i]);
      } else {
        refinements = 0;
      }
      state.dragConstraint = {constraint: payload.constraint, limited: payload.limited};
      state.lastPlan = {...payload, ok:false, pending:!payload.limited,
                        min_table_clearance_mm:payload.table_clearance_mm};
      syncVisualStage();
      performance.measure("pendant-ik-preview", {start:sent});
      requestAnimationFrame(() => {
        performance.measure("pendant-input-frame", {start:inputTime});
        for (const name of ["pendant-ik-preview", "pendant-input-frame"]) {
          if (performance.getEntriesByName(name).length > 512) performance.clearMeasures(name);
        }
      });
    }
    if (state.lastPlan.requested_tcp_xyz_m) schedulePlanValidation(state.lastPlan.requested_tcp_xyz_m);
  } catch {
    if (epoch === state.inputEpoch) {
      state.lastPlan = {ok:false, reason:"Connection lost"};
      state.queuedDeltaM = [0,0,0];
      syncVisualStage();
    }
  } finally {
    state.ikInFlight = false;
    if (epoch !== state.inputEpoch && Math.hypot(...state.queuedDeltaM) > .0001)
      void requestIkDelta([0,0,0], {frame,drag});
  }
}

function nudgeWristOrientation(rotateTarget, deltaRad) {
  if (!state.bootstrap || state.braked) return;
  const jointIdx = rotateTarget === "roll" ? 4 : 3;
  const meta = state.bootstrap.joints[jointIdx];
  if (!meta) return;
  const next = Math.max(meta.min_rad, Math.min(meta.max_rad, state.targetJoints[jointIdx] + deltaRad));
  state.targetJoints[jointIdx] = next;
  syncVisualStage();
  schedulePlanValidation();
}

function updateCameraButtons(cameras) {
  state.liveCameraInventory = Array.isArray(cameras) ? cameras : [];
  const availableIds = new Set(
    state.liveCameraInventory.filter((c) => c.available).map((c) => c.id),
  );
  document.querySelectorAll("[data-pip-cam]").forEach((btn) => {
    const id = btn.dataset.pipCam;
    const isAvail = state.liveCameraInventory.length === 0 || availableIds.has(id);
    btn.disabled = !isAvail;
    btn.classList.toggle("is-active", id === state.pipCameraId);
  });
  if (availableIds.size > 0 && !availableIds.has(state.pipCameraId)) {
    state.pipCameraId = [...availableIds][0];
    document.querySelectorAll("[data-pip-cam]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.pipCam === state.pipCameraId);
    });
  }
}

function clearAllCameraStreams() {
  if (el.pipStream) el.pipStream.removeAttribute("src");
  document.querySelectorAll("[data-grid-img]").forEach((img) => {
    img.removeAttribute("src");
  });
}

function attachPipStream() {
  if (!state.pipOpen || !state.liveSessionId) {
    clearAllCameraStreams();
    if (el.pipEmpty) el.pipEmpty.hidden = false;
    return;
  }

  const isGrid = state.pipLayout === "grid";
  if (el.pipSingleWrap) el.pipSingleWrap.hidden = isGrid;
  if (el.pipGrid) el.pipGrid.hidden = !isGrid;
  el.pipModeSingle?.classList.toggle("is-active", !isGrid);
  el.pipModeGrid?.classList.toggle("is-active", isGrid);

  if (!isGrid) {
    // Stop grid streams so ffmpeg only runs for the active single camera
    document.querySelectorAll("[data-grid-img]").forEach((img) => img.removeAttribute("src"));
    const camRow = state.liveCameraInventory.find((c) => c.id === state.pipCameraId);
    if (camRow && !camRow.available) {
      el.pipStream.removeAttribute("src");
      el.pipEmptyText.textContent = camRow.error || `${camRow.label || state.pipCameraId} not detected on loopback.`;
      el.pipEmpty.hidden = false;
      return;
    }
    el.pipEmptyText.textContent = "Opening on-demand camera stream…";
    el.pipEmpty.hidden = false;
    el.pipStream.src = `/api/live/cameras/${encodeURIComponent(state.pipCameraId)}.mjpeg?session=${encodeURIComponent(state.liveSessionId)}`;
    return;
  }

  // Multi-camera (All) layout: close single stream and open available grid tiles
  el.pipStream?.removeAttribute("src");
  for (const camId of GRID_CAMERA_IDS) {
    const img = document.querySelector(`[data-grid-img="${camId}"]`);
    const empty = document.querySelector(`[data-grid-empty="${camId}"]`);
    if (!img || !empty) continue;
    const camRow = state.liveCameraInventory.find((c) => c.id === camId);
    if (camRow && !camRow.available) {
      img.removeAttribute("src");
      empty.textContent = camRow.error || `${camRow.label || camId} unavailable`;
      empty.hidden = false;
      continue;
    }
    empty.textContent = "Connecting…";
    empty.hidden = false;
    img.src = `/api/live/cameras/${encodeURIComponent(camId)}.mjpeg?session=${encodeURIComponent(state.liveSessionId)}`;
  }
}

async function ensureLiveSession() {
  if (state.liveSessionId) return state.liveSessionId;
  const res = await fetch("/api/live/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "start" }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || "Live loopback workspace is unavailable.");
  }
  const payload = await res.json();
  const live = payload.live || {};
  if (!live.session_id) throw new Error("Live workspace did not return a lease token.");
  state.liveSessionId = live.session_id;
  state.liveHardwareDetected = Boolean(live.arm?.connected);
  state.liveSampleFresh = Boolean(live.arm?.fresh);
  state.liveSampleAgeSeconds = live.arm?.sample_age_seconds ?? null;
  state.liveTorqueExternal = Boolean(live.arm?.physical_follower_torque_enabled);
  state.livePoseSource = live.arm?.pose_source || "";
  updateCameraButtons(live.cameras?.cameras);
  scheduleLivePoll();
  return state.liveSessionId;
}

async function releaseLiveSessionIfIdle({ force = false, keepalive = false } = {}) {
  if (!force && (state.liveMirrorActive || state.pipOpen)) return;
  if (state.livePollTimer) {
    window.clearTimeout(state.livePollTimer);
    state.livePollTimer = null;
  }
  clearAllCameraStreams();
  const token = state.liveSessionId;
  state.liveSessionId = null;
  state.liveSampleAgeSeconds = null;
  state.liveSampleFresh = false;
  if (!token) return;
  try {
    await fetch("/api/live/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "stop", session_id: token }),
      keepalive,
    });
  } catch {
    // Server reaper also cleans up expired 5s leases automatically
  }
}

function scheduleLivePoll() {
  if (state.livePollTimer) window.clearTimeout(state.livePollTimer);
  if (!state.liveSessionId || (!state.liveMirrorActive && !state.pipOpen)) return;
  const intervalMs = state.liveMirrorActive ? 140 : 1800;
  state.livePollTimer = window.setTimeout(() => void pollLiveState(), intervalMs);
}

async function pollLiveState() {
  if (!state.liveSessionId || state.livePollInFlight) return;
  state.livePollInFlight = true;
  try {
    const res = await fetch(
      `/api/live/state?session=${encodeURIComponent(state.liveSessionId)}`,
      { cache: "no-store" },
    );
    if (res.status === 410 || !res.ok) {
      throw new Error("Live lease expired — returned to simulation preview.");
    }
    const live = await res.json();
    state.liveHardwareDetected = Boolean(live.arm?.connected);
    state.liveTorqueExternal = Boolean(live.arm?.physical_follower_torque_enabled);
    state.liveSampleFresh = Boolean(live.arm?.fresh);
    state.liveSampleAgeSeconds = live.arm?.sample_age_seconds ?? null;
    state.livePoseSource = live.arm?.pose_source || "";
    updateCameraButtons(live.cameras?.cameras);

    if (state.liveMirrorActive) {
      const simRad = physicalFollowerDegreesToSimRad(live.arm?.follower_degrees);
      if (live.arm?.fresh && simRad) {
        const prev = state.currentJoints;
        state.currentJoints = simRad;
        // Snap ghost to live arm once on initial connect, then leave ghost free
        // so the user can specify targets while watching live actual posture!
        if (!state.liveSnappedOnConnect) {
          state.targetJoints = [...simRad];
          state.liveSnappedOnConnect = true;
          schedulePlanValidation();
        } else if (state.tab === "settings") {
          if (isAtTarget()) {
            const now = performance.now();
            if (state.handGuideAlignedSince === null) state.handGuideAlignedSince = now;
            if (now - state.handGuideAlignedSince >= HAND_GUIDE_DWELL_MS) {
              state.handGuideAlignedSince = null;
              completeCurrentCalibrationPose();
            }
          } else {
            state.handGuideAlignedSince = null;
          }
        } else if (!state.holdingPhysicalDrag && maxJointDelta(prev, simRad) > 0.025 && !isAtTarget()) {
          if (!state.ikInFlight) schedulePlanValidation(state.lastPlan.requested_tcp_xyz_m);
        }
        syncVisualStage();
      } else if (!live.arm?.connected) {
        if (state.holdingPhysicalDrag || state.holdingPhysicalExecute) {
          state.stage?.cancelActiveDrag("hardware_disconnected");
          void stopPhysicalExecuteHold();
        }
        state.liveMirrorActive = false;
        state.liveSnappedOnConnect = false;
        addLog("Physical follower disconnected — switched to simulation preview");
        showToast("Follower disconnected — back in simulation");
        syncVisualStage();
        await releaseLiveSessionIfIdle();
        return;
      } else {
        if ((state.holdingPhysicalDrag || state.holdingPhysicalExecute) && state.execStatus?.state !== "arming" && live.arm?.connected && !live.arm?.fresh) {
          addLog("LIVE drag halted: stale live mirror telemetry");
          showToast("Stale telemetry — halting live drag & releasing torque");
          state.stage?.cancelActiveDrag("stale_feedback");
          void stopPhysicalExecuteHold();
        }
        renderLiveMirrorChrome();
      }
    } else {
      renderLiveMirrorChrome();
    }
  } catch (error) {
    if (state.holdingPhysicalDrag || state.holdingPhysicalExecute) {
      state.stage?.cancelActiveDrag("live_poll_failed");
      void stopPhysicalExecuteHold();
    }
    state.liveMirrorActive = false;
    state.liveSnappedOnConnect = false;
    state.handGuideAlignedSince = null;
    if (state.pipOpen) {
      state.pipOpen = false;
      el.pipCard.hidden = true;
      el.btnPipCamera?.classList.remove("is-active");
      el.btnPipCamera?.setAttribute("aria-pressed", "false");
    }
    addLog(String(error.message || error));
    showToast(String(error.message || error));
    await releaseLiveSessionIfIdle({ force: true });
    syncVisualStage();
    return;
  } finally {
    state.livePollInFlight = false;
  }
  scheduleLivePoll();
}

async function setLiveMirror(enabled) {
  if (!enabled) {
    if (state.holdingPhysicalDrag || state.holdingPhysicalExecute) {
      state.stage?.cancelActiveDrag("mirror_disconnected");
      await stopPhysicalExecuteHold();
    }
    state.liveDragArmed = false;
    if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
    state.liveMirrorActive = false;
    state.liveSnappedOnConnect = false;
    state.handGuideAlignedSince = null;
    addLog("Live encoder mirror disconnected");
    showToast("Simulation preview mode");
    await releaseLiveSessionIfIdle();
    syncVisualStage();
    return;
  }
  try {
    stopHoldMove();
    await ensureLiveSession();
    if (!state.liveHardwareDetected) {
      showToast("No physical SO-101 detected — staying in simulation");
      addLog("Live mirror check: no physical follower connected");
      await releaseLiveSessionIfIdle();
      syncVisualStage();
      return;
    }
    state.liveMirrorActive = true;
    state.liveSnappedOnConnect = false;
    state.handGuideAlignedSince = null;
    addLog("Live Mirror connected (zero-write read-only FK)");
    showToast("Live Mirror active · Read-only");
    syncVisualStage();
    void pollLiveState();
  } catch (error) {
    state.liveMirrorActive = false;
    state.liveSnappedOnConnect = false;
    showToast(String(error.message || error));
    syncVisualStage();
  }
}

async function setPipCameraOpen(open) {
  if (!open && (state.holdingPhysicalExecute || state.holdingPhysicalDrag)) {
    state.stage?.cancelActiveDrag("camera_closed");
    stopHoldMove();
  }
  state.pipOpen = Boolean(open);
  el.pipCard.hidden = !state.pipOpen;
  el.pipCard.classList.toggle("is-split", state.pipSplit);
  if (el.pipDockToggle) {
    el.pipDockToggle.textContent = state.pipSplit ? "PiP" : "Split";
  }
  el.btnPipCamera?.classList.toggle("is-active", state.pipOpen);
  el.btnPipCamera?.setAttribute("aria-pressed", String(state.pipOpen));
  renderLiveMirrorChrome();
  state.stage?.resize();

  if (!state.pipOpen) {
    clearAllCameraStreams();
    addLog("Closed live camera panel (streams stopped)");
    await releaseLiveSessionIfIdle();
    return;
  }
  try {
    await ensureLiveSession();
    attachPipStream();
    addLog(`Opened live cameras (${state.pipLayout === "grid" ? "all 3" : state.pipCameraId})`);
  } catch (error) {
    clearAllCameraStreams();
    el.pipEmptyText.textContent = String(error.message || error);
    el.pipEmpty.hidden = false;
  }
}

function applyExecuteStatus(execStatus) {
  if (!execStatus || typeof execStatus !== "object") return;
  if (state.execSessionId && execStatus.session_id && execStatus.session_id !== state.execSessionId) return;
  state.execStatus = execStatus;
  if (Array.isArray(execStatus.measured_degrees) && execStatus.measured_degrees.length === 6) {
    const simRad = physicalFollowerDegreesToSimRad(execStatus.measured_degrees);
    if (simRad) {
      state.currentJoints = simRad;
      state.liveDragLastFeedbackMs = performance.now();
    }
  }
  if (
    execStatus.mode === "drag"
    && execStatus.state === "dragging"
    && Array.isArray(execStatus.target_degrees)
    && execStatus.target_degrees.length === 6
  ) {
    const targetRad = physicalFollowerDegreesToSimRad(execStatus.target_degrees);
    if (targetRad) state.targetJoints = targetRad;
    state.stage?.setPlannedTrajectory([], true);
  }
  if (el.moveHoldSweep) {
    const active = ["arming", "moving", "holding", "dragging"].includes(execStatus.state);
    const pct = execStatus.state === "dragging"
      ? 100
      : active
        ? Math.round(Math.max(4, Math.min(100, Number(execStatus.progress || 0) * 100)))
        : 0;
    el.moveHoldSweep.style.width = `${pct}%`;
  }
  const terminal = ["completed", "stopped", "aborted", "error", "idle", "disabled"].includes(execStatus.state);
  if (terminal) {
    if (state.execHeartbeatTimer) {
      window.clearInterval(state.execHeartbeatTimer);
      state.execHeartbeatTimer = null;
    }
    if (state.liveDragTimer) {
      window.clearInterval(state.liveDragTimer);
      state.liveDragTimer = null;
    }
    if (state.execPollTimer) {
      window.clearTimeout(state.execPollTimer);
      state.execPollTimer = null;
    }
    if (state.holdingPhysicalExecute) {
      state.holdingPhysicalExecute = false;
    }
    if (state.holdingPhysicalDrag) {
      state.holdingPhysicalDrag = false;
      state.stage?.cancelActiveDrag("server_terminated");
    }
    if (execStatus.mode === "drag" && ["stopped", "aborted", "error"].includes(execStatus.state)) {
      state.liveDragArmed = false;
      if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
      state.targetJoints = [...state.currentJoints];
      state.lastPlan = {ok:false, pending:true};
      schedulePlanValidation();
    }
    if (execStatus.state !== "idle" && execStatus.state !== "disabled") {
      state.execSessionId = null;
    }
    if (execStatus.state === "completed" && execStatus.target_reached && execStatus.release_verified) {
      addLog(`LIVE move completed (peak err ${Number(execStatus.max_tracking_error_deg || 0).toFixed(1)}°, torque OFF verified)`);
      showToast("Move completed · Torque OFF verified");
    } else if (execStatus.state === "stopped" && execStatus.mode === "drag" && execStatus.release_verified) {
      addLog(`LIVE drag stopped (${execStatus.stop_reason || "released"}, torque OFF verified)`);
      showToast("Live drag stopped · Torque OFF verified");
    } else if (execStatus.state === "error" || execStatus.state === "aborted") {
      addLog(`LIVE ${execStatus.mode || "move"} ${execStatus.state}: ${execStatus.error || execStatus.stop_reason || "halted"}`);
      showToast(execStatus.error || `Halted (${execStatus.stop_reason || execStatus.state}) · Check release status`);
    }
  }
  syncVisualStage();
}

function scheduleExecSettlePoll() {
  if (state.execPollTimer) window.clearTimeout(state.execPollTimer);
  state.execPollTimer = window.setTimeout(async () => {
    try {
      const res = await fetch("/api/pendant/execute/status", {
        cache: "no-store",
        headers: executeHeaders(false),
      });
      if (!res.ok) return;
      const data = await res.json();
      applyExecuteStatus(data);
      if (["arming", "moving", "holding", "dragging", "releasing"].includes(data.state)) {
        scheduleExecSettlePoll();
      }
    } catch {
      // Stop polling on transient disconnect
    }
  }, 140);
}

async function startPhysicalExecuteHold() {
  if (!canArmLiveExecute() || state.holdingPhysicalExecute || state.holdingPhysicalDrag) {
    showToast("Complete SyncRoute, Live Mirror, and safety gates first");
    return;
  }
  if (state.execSessionId || isLiveExecutionActive()) return;
  const gesture = state.gesture = crypto.randomUUID();
  state.sequence = 0;
  state.holdingPhysicalExecute = true;
  renderStatusPill();
  try {
    const res = await fetch("/api/pendant/execute/start", {
      method: "POST",
      headers: executeHeaders(true),
      body: JSON.stringify({
        gesture_id: gesture, live_session_id: state.liveSessionId,
        preview_start_joints_rad: state.lastPlan.start_joints_rad,
        target_joints_rad: state.targetJoints,
        plan_sha256: state.lastPlan.plan_sha256,
        motion_sha256: state.lastPlan.motion_sha256,
        requested_tcp_xyz_m: state.lastPlan.requested_tcp_xyz_m,
        speed_percent: state.speedPercent,
        use_feedforward: Boolean(el.chkUseFf?.checked),
        workcell_clear_confirmed: Boolean(el.chkWorkcellClear?.checked),
        supply_cutoff_ready: Boolean(el.chkCutoffReady?.checked),
      }),
    });
    const payload = await res.json().catch(() => ({}));
    if (gesture !== state.gesture) {
      if (payload.execute?.session_id) void fetch("/api/pendant/execute/release", {
        method:"POST", headers:executeHeaders(), keepalive:true,
        body:JSON.stringify({session_id:payload.execute.session_id})});
      return;
    }
    if (!res.ok || !payload.ok || !payload.execute) {
      state.holdingPhysicalExecute = false;
      const msg = payload.error || "Could not start physical move.";
      addLog(`LIVE execute refused: ${msg}`);
      showToast(msg);
      renderStatusPill();
      return;
    }
    state.execSessionId = payload.execute.session_id;
    addLog(`Armed LIVE move (${state.speedPercent}% speed, deadman held)`);
    applyExecuteStatus(payload.execute);

    // If user already released while start request was in flight, immediately release!
    if (!state.holdingPhysicalExecute) {
      void stopPhysicalExecuteHold();
      return;
    }

    if (state.execHeartbeatTimer) window.clearInterval(state.execHeartbeatTimer);
    let sending = false;
    state.execHeartbeatTimer = window.setInterval(async () => {
      if (sending || gesture !== state.gesture || !state.holdingPhysicalExecute || !state.execSessionId) return;
      if (!cameraVisible()) return stopPhysicalExecuteHold();
      sending = true;
      try {
        const hb = await fetch("/api/pendant/execute/heartbeat", {
          method: "POST",
          headers: executeHeaders(true),
          body: JSON.stringify({session_id:state.execSessionId, gesture_id:gesture, ready_token:state.execStatus?.ready_token, seq:++state.sequence}),
        });
        if (gesture !== state.gesture) return;
        if (!hb.ok) {
          void stopPhysicalExecuteHold();
          return;
        }
        const hbPayload = await hb.json();
        if (gesture === state.gesture && hbPayload.execute) applyExecuteStatus(hbPayload.execute);
      } catch {
        if (gesture === state.gesture) void stopPhysicalExecuteHold();
      } finally {
        sending = false;
      }
    }, 100);
  } catch (error) {
    if (gesture !== state.gesture) return;
    state.holdingPhysicalExecute = false;
    showToast(String(error.message || error));
    renderStatusPill();
  }
}

async function sendLiveDragTick() {
  if (!state.holdingPhysicalDrag || !state.execSessionId || state.liveDragInFlight) return;
  if (!cameraVisible()) return stopPhysicalExecuteHold();
  const feedbackAgeMs = performance.now() - state.liveDragLastFeedbackMs;
  if (state.liveDragLastFeedbackMs > 0 && feedbackAgeMs > 550) {
    addLog("LIVE drag halted: stale feedback (>550 ms)");
    showToast("Stale feedback — halting live drag & releasing torque");
    state.stage?.cancelActiveDrag("stale_feedback");
    void stopPhysicalExecuteHold();
    return;
  }
  state.liveDragInFlight = state.gesture;
  state.liveDragLastSendMs = performance.now();
  const body = {session_id:state.execSessionId, gesture_id:state.gesture, ready_token:state.execStatus?.ready_token, seq:++state.sequence};
  const serverDragging = state.execStatus?.state === "dragging";
  const version = state.liveDragVersion;
  if ((state.liveDragDirty || state.liveDragRenewTarget) && serverDragging) {
    state.liveDragDirty = false;
    if (Array.isArray(state.liveDragTcpM) && !state.liveDragWristDelta.pitch && !state.liveDragWristDelta.roll) {
      // Renew only the most recently admitted local step while the same
      // pointer remains captured. Never replay a rejected displacement.
      body.target_tcp_xyz_m = [...state.liveDragTcpM];
      body.approach_mode = state.approachMode;
    }
    if (Math.abs(state.liveDragWristDelta.pitch) > 1e-4) {
      state.liveDragRenewTarget = false;
      body.delta_wrist_pitch_rad = state.liveDragWristDelta.pitch;
      state.liveDragWristDelta.pitch = 0;
    }
    if (Math.abs(state.liveDragWristDelta.roll) > 1e-4) {
      state.liveDragRenewTarget = false;
      body.delta_wrist_roll_rad = state.liveDragWristDelta.roll;
      state.liveDragWristDelta.roll = 0;
    }
    body.constrain_cartesian = Boolean(body.target_tcp_xyz_m && !body.delta_wrist_pitch_rad && !body.delta_wrist_roll_rad);
  }
  try {
    const res = await fetch("/api/pendant/execute/drag/update", {
      method: "POST",
      headers: executeHeaders(true),
      body: JSON.stringify(body),
    });
    if (body.gesture_id !== state.gesture) return;
    if (!res.ok) {
      addLog(`LIVE drag update refused (HTTP ${res.status}) — releasing torque`);
      state.stage?.cancelActiveDrag("http_error");
      void stopPhysicalExecuteHold();
      return;
    }
    const payload = await res.json();
    if (payload.execute) {
      if (state.execSessionId !== body.session_id || !state.holdingPhysicalDrag) return;
      const admitted = payload.execute.drag_target_tcp_mm;
      if (version === state.liveDragVersion && body.constrain_cartesian && Array.isArray(admitted) && admitted.length === 3 && admitted.every(Number.isFinite)) {
        // Drop movement the server could not admit. Keep pointer input that
        // arrived during the request so reversing works at a boundary.
        state.liveDragRenewTarget = !payload.execute.drag_target_blocked;
        state.liveDragTcpM = admitted.map((mm, i) =>
          mm / 1000 + (state.liveDragTcpM[i] - body.target_tcp_xyz_m[i]));
      }
      state.liveDragLastFeedbackMs = performance.now();
      applyExecuteStatus(payload.execute);
    }
  } catch {
    if (body.gesture_id !== state.gesture) return;
    addLog("LIVE drag halted: network loss — releasing torque");
    showToast("Network loss — live drag halted");
    state.stage?.cancelActiveDrag("network_loss");
    void stopPhysicalExecuteHold();
  } finally {
    if (state.liveDragInFlight === body.gesture_id) state.liveDragInFlight = false;
  }
}

async function startPhysicalDragHold() {
  if (!isLiveDragArmed() || state.holdingPhysicalDrag || state.holdingPhysicalExecute) {
    return;
  }
  if (state.execSessionId || isLiveExecutionActive()) return;
  const gesture = state.gesture = crypto.randomUUID();
  state.sequence = 0;
  state.holdingPhysicalDrag = true;
  state.liveDragRenewTarget = false;
  state.liveDragVersion++;
  state.liveDragTcpM = null;
  state.liveDragDirty = false;
  state.liveDragWristDelta = { pitch: 0, roll: 0 };
  state.liveDragLastFeedbackMs = performance.now();
  syncVisualStage();

  try {
    const res = await fetch("/api/pendant/execute/drag/start", {
      method: "POST",
      headers: executeHeaders(true),
      body: JSON.stringify({
        gesture_id: gesture, live_session_id: state.liveSessionId,
        preview_start_joints_rad: state.currentJoints,
        measured_sample_age_s:
          state.liveSampleFresh && Number.isFinite(state.liveSampleAgeSeconds)
            ? state.liveSampleAgeSeconds
            : 999.0,
        speed_percent: state.speedPercent,
        use_feedforward: Boolean(el.chkUseFf?.checked),
        workcell_clear_confirmed: Boolean(el.chkWorkcellClear?.checked),
        supply_cutoff_ready: Boolean(el.chkCutoffReady?.checked),
        live_drag_armed: true,
      }),
    });
    const payload = await res.json().catch(() => ({}));
    if (gesture !== state.gesture) {
      if (payload.execute?.session_id) void fetch("/api/pendant/execute/release", {
        method:"POST", headers:executeHeaders(), keepalive:true,
        body:JSON.stringify({session_id:payload.execute.session_id})});
      return;
    }
    if (!res.ok || !payload.ok || !payload.execute) {
      state.holdingPhysicalDrag = false;
      state.stage?.cancelActiveDrag("start_refused");
      const msg = payload.error || "Could not start live drag.";
      addLog(`LIVE drag refused: ${msg}`);
      showToast(msg);
      syncVisualStage();
      return;
    }
    state.execSessionId = payload.execute.session_id;
    state.liveDragLastFeedbackMs = performance.now();
    addLog(`Armed LIVE drag (${state.speedPercent}% speed, held gizmo = deadman)`);
    applyExecuteStatus(payload.execute);

    // If pointer released while arming request was in flight, immediately release!
    if (!state.holdingPhysicalDrag) {
      void stopPhysicalExecuteHold();
      return;
    }

    if (state.liveDragTimer) window.clearInterval(state.liveDragTimer);
    state.liveDragTimer = window.setInterval(() => {
      void sendLiveDragTick();
    }, 100);
    if (state.liveDragDirty && payload.execute.state === "dragging") {
      void sendLiveDragTick();
    }
  } catch (error) {
    if (gesture !== state.gesture) return;
    state.holdingPhysicalDrag = false;
    state.stage?.cancelActiveDrag("start_error");
    showToast(String(error.message || error));
    syncVisualStage();
  }
}

async function stopPhysicalExecuteHold({ keepalive = false } = {}) {
  state.gesture = null;
  state.liveDragInFlight = false;
  state.holdingPhysicalExecute = false;
  state.holdingPhysicalDrag = false;
  state.liveDragDirty = false;
  if (state.execHeartbeatTimer) {
    window.clearInterval(state.execHeartbeatTimer);
    state.execHeartbeatTimer = null;
  }
  if (state.liveDragTimer) {
    window.clearInterval(state.liveDragTimer);
    state.liveDragTimer = null;
  }
  if (el.moveHoldSweep) el.moveHoldSweep.style.width = "0%";
  const sid = state.execSessionId;
  if (!sid) {
    syncVisualStage();
    return;
  }
  try {
    const res = await fetch("/api/pendant/execute/release", {
      method: "POST",
      headers: executeHeaders(true),
      body: JSON.stringify({ session_id: sid }),
      keepalive,
    });
    if (!keepalive && res.ok) {
      const payload = await res.json().catch(() => ({}));
      if (payload.execute) applyExecuteStatus(payload.execute);
      if (payload.execute && ["arming", "moving", "holding", "dragging", "releasing"].includes(payload.execute.state)) {
        scheduleExecSettlePoll();
      }
    }
  } catch {
    showToast("Connection lost · Check torque release at the bench");
  }
  syncVisualStage();
}

async function triggerEmergencyStop() {
  state.stage?.cancelActiveDrag("operator_estop");
  stopHoldMove();
  state.braked = true;
  state.liveDragArmed = false;
  if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
  if (el.btnBrake) {
    el.btnBrake.classList.add("is-braked");
    el.btnBrake.setAttribute("aria-pressed", "true");
  }
  state.holdingPhysicalExecute = false;
  state.holdingPhysicalDrag = false;
  if (state.execHeartbeatTimer) {
    window.clearInterval(state.execHeartbeatTimer);
    state.execHeartbeatTimer = null;
  }
  if (state.liveDragTimer) {
    window.clearInterval(state.liveDragTimer);
    state.liveDragTimer = null;
  }
  if (el.moveHoldSweep) el.moveHoldSweep.style.width = "0%";
  addLog("E-STOP triggered — halting motion & releasing servo torque");
  showToast("E-STOP sent — releasing torque");
  if (state.physicalExecuteEnabled || state.operatorToken) {
    try {
      const res = await fetch("/api/pendant/execute/estop", {
        method: "POST",
        headers: executeHeaders(false),
      });
      if (res.ok) {
        const payload = await res.json().catch(() => ({}));
        if (payload.execute) applyExecuteStatus(payload.execute);
        scheduleExecSettlePoll();
      }
    } catch {
      // Watchdog releases torque automatically
    }
  }
  syncVisualStage();
}

async function unlockOperator(password) {
  if (el.operatorAuthError) el.operatorAuthError.hidden = true;
  try {
    const res = await fetch("/api/operator/unlock", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ operator_password: password }),
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok || !payload.ok || !payload.operator_token) {
      if (el.operatorAuthError) {
        el.operatorAuthError.textContent = payload.error || "Operator unlock refused.";
        el.operatorAuthError.hidden = false;
      }
      return;
    }
    state.operatorToken = String(payload.operator_token);
    state.operatorUnlocked = true;
    if (el.operatorPasswordInput) el.operatorPasswordInput.value = "";
    addLog("Operator mode unlocked on private network");
    showToast("Operator unlocked — confirm gates to arm");
    await probeExecuteCapability();
    if (gatewayEntry === "private-operator" && state.operatorUnlocked) {
      state.pipSplit = true;
      if (!state.pipOpen) await setPipCameraOpen(true);
      if (state.operatorUnlocked && !state.liveMirrorActive) await setLiveMirror(true);
    }
  } catch (error) {
    if (el.operatorAuthError) {
      el.operatorAuthError.textContent = String(error.message || error);
      el.operatorAuthError.hidden = false;
    }
  }
}

async function lockOperator() {
  state.stage?.cancelActiveDrag("operator_lock");
  state.liveDragArmed = false;
  if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
  const headers = executeHeaders(false);
  state.operatorToken = null;
  state.operatorUnlocked = false;
  state.physicalExecuteEnabled = false;
  try {
    await fetch("/api/operator/lock", { method: "POST", headers });
  } catch {
    // Ignore network error after local lock
  }
  addLog("Operator locked & E-STOP sent");
  showToast("Operator locked · Read-only");
  await probeExecuteCapability();
}

function startHoldMove({ allowLive = false } = {}) {
  if (state.braked) {
    showToast("Brake engaged — tap brake to release");
    return;
  }
  if (state.tab === "move" && state.executionMode === "live") {
    if (!allowLive) {
      showToast("Hold the on-screen LIVE button directly to move hardware");
      return;
    }
    void startPhysicalExecuteHold();
    return;
  }
  if (state.liveMirrorActive) {
    if (state.tab === "settings" && !state.captured[state.calIndex]) {
      completeCurrentCalibrationPose();
      showToast(`Captured hand-guided pose ${state.calIndex + 1}`);
    } else {
      showToast("Switch Execution to Live Hardware to move the physical arm");
    }
    return;
  }
  if (state.lastPlan?.ok === false) {
    showToast("Blocked by SyncRoute — adjust target before previewing");
    return;
  }
  if (state.tab === "settings" && state.captured.every(Boolean) && isAtTarget()) {
    resetCalibrationSweep();
    return;
  }
  if (isAtTarget()) return;
  if (!state.lastPlan.trajectory_validated || !state.lastPlan.trajectory_rad?.length) return;
  state.previewStart = performance.now();
  state.previewPlan = state.lastPlan;
  state.holdingMove = true;
  renderStatusPill();
  renderCalibrationCard();
}

function stopHoldMove() {
  if (state.holdingPhysicalExecute || state.holdingPhysicalDrag) {
    void stopPhysicalExecuteHold();
  }
  if (!state.holdingMove) return;
  state.holdingMove = false;
  schedulePlanValidation(state.previewPlan?.requested_tcp_xyz_m);
  if (el.holdSweep) el.holdSweep.style.width = "0%";
  renderStatusPill();
  renderCalibrationCard();
}

function bindDeadmanButton(button, { allowLive = false } = {}) {
  if (!button) return;
  button.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || button.disabled) return;
    button.setPointerCapture(event.pointerId);
    startHoldMove({ allowLive });
  });
  const release = (event) => {
    stopHoldMove();
    if (event?.pointerId !== undefined && button.hasPointerCapture(event.pointerId)) {
      button.releasePointerCapture(event.pointerId);
    }
  };
  button.addEventListener("pointerup", release);
  button.addEventListener("pointercancel", release);
  button.addEventListener("lostpointercapture", release);
  button.addEventListener("lostpointercapture", () => stopHoldMove());
}

function resetCalibrationSweep() {
  if (!state.bootstrap) return;
  if (state.autoAdvanceTimer) window.clearTimeout(state.autoAdvanceTimer);
  state.captured = state.bootstrap.calibration_poses.map(() => false);
  selectCalibrationPose(0, { announce: true });
  showToast("Calibration preview sweep reset");
}

function completeCurrentCalibrationPose() {
  const poses = state.bootstrap?.calibration_poses || [];
  if (!poses.length || state.tab !== "settings") return;
  if (!state.captured[state.calIndex]) {
    state.captured[state.calIndex] = true;
    addLog(`Previewed dome pose ${state.calIndex + 1}/${poses.length}: ${poses[state.calIndex].title}`);
    syncVisualStage();

    const nextIdx = state.captured.findIndex((done, i) => !done && i > state.calIndex);
    const wrapIdx = nextIdx >= 0 ? nextIdx : state.captured.findIndex((done) => !done);
    if (wrapIdx >= 0) {
      if (state.autoAdvanceTimer) window.clearTimeout(state.autoAdvanceTimer);
      state.autoAdvanceTimer = window.setTimeout(() => {
        if (state.tab === "settings" && !state.holdingMove) {
          selectCalibrationPose(wrapIdx);
        }
      }, 950);
    } else {
      showToast("All 6 dome viewpoints previewed");
    }
  }
}


function stepMotionLoop(now) {
  if (state.holdingMove && !state.braked && !state.liveMirrorActive && state.bootstrap) {
    const plan = state.previewPlan;
    const rows = plan.trajectory_rad;
    const frame = Math.min(rows.length-1, (now-state.previewStart)*plan.control_hz/1000);
    const i = Math.max(0, Math.floor(frame));
    const next = rows[Math.min(i+1,rows.length-1)];
    state.currentJoints = rows[i].map((x,k)=>x+(next[k]-x)*Math.max(0,frame-i));
    if (el.moveHoldSweep) el.moveHoldSweep.style.width = (100*i/(rows.length-1))+"%";
    if (i === rows.length-1) {
      state.holdingMove = false;
      completeCurrentCalibrationPose();
      schedulePlanValidation(plan.requested_tcp_xyz_m);
    }
    syncVisualStage();
  }
  requestAnimationFrame(stepMotionLoop);
}

async function probeExecuteCapability() {
  try {
    const res = await fetch("/api/pendant/execute/status", {
      cache: "no-store",
      headers: executeHeaders(false),
    });
    if (!res.ok) return;
    const data = await res.json();
    state.operatorAuthRequired = Boolean(data.operator_auth_required);
    state.operatorModeConfigured = Boolean(data.operator_mode_configured);
    const operatorLink = document.querySelector("#pendant-operator-link");
    if (operatorLink) operatorLink.hidden = !state.operatorModeConfigured;
    state.operatorUnlocked = Boolean(data.operator_unlocked);
    if (state.operatorAuthRequired && !state.operatorUnlocked) {
      state.operatorToken = null;
    }
    state.physicalExecuteEnabled = Boolean(data.enabled && data.hardware_reviewed);
    state.execStatus = data;
    renderExecutionGateUI();
    renderStatusPill();
  } catch {
    state.physicalExecuteEnabled = false;
  }
}

async function probeLoopbackGateway() {
  await probeExecuteCapability();
  if (state.bootstrap.read_only) {
    el.gatewayStatusCopy.textContent = "Simulation only. Hardware and cameras are offline.";
    return;
  }
  try {
    const res = await fetch("/api/live/status", { cache: "no-store" });
    if (!res.ok) {
      el.gatewayStatusCopy.textContent = "Read-only Studio mode — hardware gateway is disabled.";
      return;
    }
    const payload = await res.json();
    const ready = Boolean(payload?.arm?.connected);
    state.liveHardwareDetected = ready;
    updateCameraButtons(payload?.cameras?.cameras);
    renderLiveMirrorChrome();
    renderExecutionGateUI();
    renderStatusPill();
    el.gatewayStatusCopy.textContent = ready
      ? state.physicalExecuteEnabled
        ? "SO-101 follower detected · Physical execute enabled on loopback (deadman hold + checked path required)."
        : "SO-101 detected · Read-only mirror available. Physical control requires supervised review."
      : "No physical SO-101 detected — running in full MuJoCo workcell simulation & SyncRoute planner.";
  } catch {
    el.gatewayStatusCopy.textContent = "Running in browser MuJoCo simulation & SyncRoute planner.";
  }
}

async function init() {
  if (gatewayEntry === "private-operator") {
    state.executionMode = "live";
    document.querySelector("#pendant-operator-entry").hidden = false;
  } else if (gatewayEntry === "private-viewer") {
    document.querySelector("#pendant-viewer-entry").hidden = false;
  }
  addLog("Initializing canonical SO-101 workcell stage");
  const res = await fetch("/api/pendant/bootstrap", { cache: "no-store" });
  if (!res.ok) throw new Error("Could not load /api/pendant/bootstrap.");
  const bootstrap = await res.json();
  state.bootstrap = bootstrap;
  const folded = bootstrap.read_only && new URLSearchParams(location.search).get("start") === "folded";
  state.currentJoints = [...(folded ? bootstrap.folded_fixture_rad : bootstrap.home.joints_rad)];
  state.targetJoints = [...state.currentJoints];
  state.captured = bootstrap.calibration_poses.map(() => false);
  state.waypoints = loadSavedWaypoints();
  state.lastPlan = {
    ok: Boolean(bootstrap.home.sync_route_ok !== false),
    sync_route_ok: Boolean(bootstrap.home.sync_route_ok !== false),
    sync_route_error: null,
    reason: null,
    ik_residual_mm: 0,
    min_table_clearance_mm: bootstrap.home.table_clearance_mm,
    min_housing_gap_mm: bootstrap.home.housing_gap_mm,
    waypoints_xyz_m: [],
  };

  state.stage = new PendantStage3D({
    canvas: el.canvas,
    onGizmoDragStart: () => {
      state.inputEpoch++;
      state.queuedDeltaM = [0,0,0];
      if (state.braked) return;
      if (state.tab === "move" && isLiveDragArmed()) {
        void startPhysicalDragHold();
      }
    },
    onGizmoDrag: ({ deltaWorldM }) => {
      if (state.braked) return;
      if (state.holdingPhysicalDrag) {
        if (!state.execSessionId || state.execStatus?.state !== "dragging") return;
        const measured = state.stage.getActiveTcpWorldPosition();
        if (!state.liveDragTcpM) state.liveDragTcpM = [...measured];
        // Take up lag on the reversed axis immediately. Preserve tangential input.
        for (let i = 0; i < 3; i++) {
          if ((state.liveDragTcpM[i] - measured[i]) * deltaWorldM[i] < -1e-7) {
            state.liveDragTcpM[i] = measured[i];
            state.liveDragVersion++;
          }
        }
        state.liveDragTcpM[0] += deltaWorldM[0];
        state.liveDragTcpM[1] += deltaWorldM[1];
        state.liveDragTcpM[2] += deltaWorldM[2];
        state.liveDragDirty = true;
        if (performance.now() - state.liveDragLastSendMs >= 60) {
          void sendLiveDragTick();
        }
        return;
      }
      void requestIkDelta(deltaWorldM, { frame: "world", drag:true });
    },
    onGizmoRotate: ({ rotateTarget, deltaRad }) => {
      if (state.braked) return;
      if (state.holdingPhysicalDrag) {
        if (!state.execSessionId || state.execStatus?.state !== "dragging") return;
        if (rotateTarget === "roll") state.liveDragWristDelta.roll += deltaRad;
        else state.liveDragWristDelta.pitch += deltaRad;
        state.liveDragDirty = true;
        if (performance.now() - state.liveDragLastSendMs >= 60) {
          void sendLiveDragTick();
        }
        return;
      }
      nudgeWristOrientation(rotateTarget, deltaRad);
    },
    onGizmoDragEnd: ({ reason }) => {
      if (reason !== "pointerup") {
        state.inputEpoch++;
        state.queuedDeltaM = [0,0,0];
        if (!state.holdingPhysicalDrag) schedulePlanValidation(state.lastPlan.requested_tcp_xyz_m);
      }
      if (state.holdingPhysicalDrag) {
        addLog(`LIVE drag ended (${reason || "pointerup"}) — releasing torque`);
        void stopPhysicalExecuteHold();
      }
    },
    onBoardPick: ({ worldPointM }) => {
      if (state.tab !== "move" || state.braked) return;
      const targetZ = Math.max(
        worldPointM[2] + state.hoverHeightM,
        (state.bootstrap.workcell?.board_top_z_m ?? 0.8) + 0.035,
      );
      void planToWorldXyz([worldPointM[0], worldPointM[1], targetZ], {
        announce: `Board pick (${Math.round(worldPointM[0] * 1000)}, ${Math.round(worldPointM[1] * 1000)}, ${Math.round(targetZ * 1000)} mm)`,
      });
    },
  });
  await state.stage.load(bootstrap);
  document.querySelectorAll("[data-plane]").forEach(button => button.onclick = () => {
    if (state.stage.dragState) return;
    state.stage.planeMode = button.dataset.plane;
    document.querySelectorAll("[data-plane]").forEach(el => el.setAttribute("aria-pressed", String(el===button)));
    renderLiveMirrorChrome();
  });
  document.querySelector("#precision").ontoggle = e => state.stage.setPrecision(e.target.open);
  document.querySelector("#ready-preview").onclick = () => {
    state.dragConstraint = null;
    void runPlanRequest({start_joints_rad:state.currentJoints, get_ready:true});
  };
  el.chkUseFf.onchange = () => schedulePlanValidation(state.lastPlan.requested_tcp_xyz_m);
  populateTargetPresets();
  updateJogButtonLabels();
  buildJointSliders();
  renderWaypoints();
  setActiveTab("move");
  if (folded) schedulePlanValidation();
  addLog(`Loaded ${bootstrap.robot_name} (${bootstrap.workcell_id})`);
  void probeLoopbackGateway();
  requestAnimationFrame(stepMotionLoop);
}

// Navigation tabs
document.querySelectorAll(".dock-tab").forEach((btn) => {
  btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
});

// Deadman buttons (only Move button allows gated Live Hardware execute via pointer hold)
bindDeadmanButton(el.holdMoveBtn, { allowLive: false });
bindDeadmanButton(el.moveHoldBtn, { allowLive: true });
bindDeadmanButton(el.teachHoldBtn, { allowLive: false });

// Execution authority switch (Sim Preview vs Live Hardware)
document.querySelectorAll("[data-exec-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const next = btn.dataset.execMode === "live" ? "live" : "sim";
    if (next === state.executionMode) return;
    if (next === "sim") {
      state.stage?.cancelActiveDrag("mode_changed");
      state.liveDragArmed = false;
      if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
    }
    stopHoldMove();
    state.executionMode = next;
    if (next === "live") {
      addLog("Switched to Live Hardware execution mode (confirm gates & hold deadman to move)");
      showToast(
        state.physicalExecuteEnabled
          ? "Live Hardware mode · Confirm safety gates"
          : "Live Hardware disabled on server",
      );
    } else {
      addLog("Switched to Sim Preview mode (physical_authority: false)");
      showToast("Sim Preview mode");
    }
    renderExecutionGateUI();
    renderStatusPill();
  });
});

el.chkWorkcellClear?.addEventListener("change", () => {
  if (!el.chkWorkcellClear.checked && (state.holdingPhysicalDrag || state.holdingPhysicalExecute)) {
    state.stage?.cancelActiveDrag("gate_unchecked");
    void stopPhysicalExecuteHold();
  }
  syncVisualStage();
});
el.chkCutoffReady?.addEventListener("change", () => {
  if (!el.chkCutoffReady.checked && (state.holdingPhysicalDrag || state.holdingPhysicalExecute)) {
    state.stage?.cancelActiveDrag("gate_unchecked");
    void stopPhysicalExecuteHold();
  }
  syncVisualStage();
});
el.chkLiveDragArm?.addEventListener("change", () => {
  state.liveDragArmed = Boolean(el.chkLiveDragArm.checked && canEnableLiveDragArm());
  if (!state.liveDragArmed && state.holdingPhysicalDrag) {
    state.stage?.cancelActiveDrag("live_drag_disarmed");
    void stopPhysicalExecuteHold();
  }
  if (state.liveDragArmed) {
    // Snap ghost to measured pose so live drag begins smoothly with zero jump
    state.targetJoints = [...state.currentJoints];
    addLog("LIVE DRAG ARMED · Grab & hold 3D gizmo to move physical SO-101");
    showToast("Live drag armed · Hold the orange handle");
  } else {
    addLog("Live Drag disarmed");
  }
  syncVisualStage();
});
el.operatorAuthBox?.addEventListener("submit", (event) => {
  event.preventDefault();
  const pw = el.operatorPasswordInput?.value || "";
  void unlockOperator(pw);
});
el.operatorLockBtn?.addEventListener("click", () => {
  void lockOperator();
});
el.liveExecConnectMirror?.addEventListener("click", () => {
  void setLiveMirror(true);
});
el.liveExecOpenCameras?.addEventListener("click", () => {
  state.pipSplit = true;
  void setPipCameraOpen(true);
});
el.estopBtn?.addEventListener("click", () => {
  void triggerEmergencyStop();
});

for (const event of ["blur","offline","pagehide"]) window.addEventListener(event, () => {
  state.stage?.cancelActiveDrag(event);
  stopHoldMove();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { state.stage?.cancelActiveDrag("hidden"); stopHoldMove(); }
});
// Direct XYZ target form
el.xyzTargetForm?.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.braked) {
    showToast("Release brake before targeting");
    return;
  }
  const xMm = Number(el.targetXInput?.value);
  const yMm = Number(el.targetYInput?.value);
  const zMm = Number(el.targetZInput?.value);
  if (![xMm, yMm, zMm].every(Number.isFinite)) {
    showToast("Enter finite X, Y, Z coordinates in mm");
    return;
  }
  void planToWorldXyz([xMm / 1000, yMm / 1000, zMm / 1000], {
    announce: `Target (${xMm.toFixed(0)}, ${yMm.toFixed(0)}, ${zMm.toFixed(0)} mm)`,
  });
});

// Preset / Chessboard square selector
el.targetPresetSelect?.addEventListener("change", () => {
  const val = el.targetPresetSelect.value;
  if (!val || !state.bootstrap?.workcell) return;
  if (val.startsWith("preset:")) {
    const id = val.slice(7);
    const preset = (state.bootstrap.workcell.presets || []).find((p) => p.id === id);
    if (preset) {
      state.targetJoints = [...preset.joints_rad];
      syncVisualStage();
      void runPlanRequest({
        start_joints_rad: state.currentJoints,
        target_joints_rad: preset.joints_rad,
      });
      addLog(`Planned preset: ${preset.label}`);
      showToast(`Target: ${preset.label}`);
    }
  } else if (val.startsWith("square:")) {
    const sq = val.slice(7);
    const center = state.bootstrap.workcell.board_squares?.[sq];
    if (center) {
      const target = [center[0], center[1], center[2] + state.hoverHeightM];
      void planToWorldXyz(target, {
        announce: `Above ${sq.toUpperCase()} (+${Math.round(state.hoverHeightM * 1000)} mm)`,
      });
    }
  }
  el.targetPresetSelect.value = "";
});

el.hoverHeightSelect?.addEventListener("change", () => {
  const h = Number(el.hoverHeightSelect.value);
  if (Number.isFinite(h) && h > 0) state.hoverHeightM = h;
});

// Coordinate frame toggle (World vs Tool — keeps 3D gizmo and jog buttons aligned!)
document.querySelectorAll("[data-gizmo-frame]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.gizmoFrame = btn.dataset.gizmoFrame === "tool" ? "tool" : "world";
    document.querySelectorAll("[data-gizmo-frame]").forEach((item) => {
      item.classList.toggle("is-active", item.dataset.gizmoFrame === state.gizmoFrame);
    });
    state.stage?.setGizmoFrame(state.gizmoFrame);
    showToast(`Jog & gizmo frame: ${state.gizmoFrame === "tool" ? "Tool" : "World"}`);
  });
});

// Jog step size toggle (2 / 10 / 25 mm)
document.querySelectorAll("[data-step-mm]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.stepMm = Number(btn.dataset.stepMm) || 10;
    document.querySelectorAll("[data-step-mm]").forEach((item) => {
      item.classList.toggle("is-active", Number(item.dataset.stepMm) === state.stepMm);
    });
    updateJogButtonLabels();
  });
});

// Orientation approach mode toggle (Keep / Down / Free)
document.querySelectorAll("[data-approach-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.approachMode = btn.dataset.approachMode || "preserve";
    document.querySelectorAll("[data-approach-mode]").forEach((item) => {
      item.classList.toggle("is-active", item.dataset.approachMode === state.approachMode);
    });
  });
});

// Calibration preview controls
el.calSkipBtn?.addEventListener("click", () => {
  if (state.captured.every(Boolean)) {
    resetCalibrationSweep();
    return;
  }
  selectCalibrationPose(state.calIndex + 1, { announce: true });
});

el.calResetBtn?.addEventListener("click", () => resetCalibrationSweep());

el.calHelpToggle?.addEventListener("click", () => {
  const next = el.calHelpBox.hidden;
  el.calHelpBox.hidden = !next;
  el.calHelpToggle.setAttribute("aria-expanded", String(next));
});

el.appearanceSelect?.addEventListener("change", () => {
  state.stage?.setAppearanceMode(el.appearanceSelect.value);
  showToast(
    el.appearanceSelect.value === "workcell_original"
      ? "Workcell original materials"
      : "Studio Matte Graphite",
  );
});

// Move TCP / Joints space toggle
document.querySelectorAll("[data-move-space]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.moveSpace = btn.dataset.moveSpace;
    document.querySelectorAll("[data-move-space]").forEach((item) => {
      const active = item.dataset.moveSpace === state.moveSpace;
      item.classList.toggle("is-active", active);
      item.setAttribute("aria-selected", String(active));
    });
    el.moveCartesianBody.hidden = state.moveSpace !== "cartesian";
    el.moveJointsBody.hidden = state.moveSpace !== "joints";
  });
});

// Axis jog buttons (uses active stepMm & gizmoFrame!)
document.querySelectorAll("[data-jog-axis]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (state.braked) {
      showToast("Release brake before jogging");
      return;
    }
    const axis = Number(btn.dataset.jogAxis);
    const sign = Number(btn.dataset.jogSign) || 1;
    const delta = [0, 0, 0];
    delta[axis] = (sign * state.stepMm) / 1000;
    void requestIkDelta(delta, { frame: state.gizmoFrame });
  });
});

document.querySelectorAll("[data-wrist-rot]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (state.braked) {
      showToast("Release brake before rotating wrist");
      return;
    }
    const deg = Number(btn.dataset.wristDeg) || 0;
    nudgeWristOrientation(btn.dataset.wristRot, (deg * Math.PI) / 180);
  });
});

// Live mirror & camera panel controls
el.authorityChip?.addEventListener("click", () => {
  void setLiveMirror(!state.liveMirrorActive);
});

el.teachLiveMirrorBtn?.addEventListener("click", () => {
  void setLiveMirror(!state.liveMirrorActive);
});

el.topCamerasBtn?.addEventListener("click", () => {
  void setPipCameraOpen(!state.pipOpen);
});

el.btnPipCamera?.addEventListener("click", () => {
  void setPipCameraOpen(!state.pipOpen);
});

el.pipCloseBtn?.addEventListener("click", () => {
  void setPipCameraOpen(false);
});

el.pipDockToggle?.addEventListener("click", () => {
  state.pipSplit = !state.pipSplit;
  el.pipCard.classList.toggle("is-split", state.pipSplit);
  if (el.pipDockToggle) {
    el.pipDockToggle.textContent = state.pipSplit ? "PiP" : "Split";
  }
  state.stage?.resize();
});

el.pipModeSingle?.addEventListener("click", () => {
  if (state.pipLayout === "single") return;
  state.pipLayout = "single";
  attachPipStream();
});

el.pipModeGrid?.addEventListener("click", () => {
  if (state.pipLayout === "grid") return;
  state.pipLayout = "grid";
  attachPipStream();
});

document.querySelectorAll("[data-pip-cam]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    state.pipCameraId = btn.dataset.pipCam;
    document.querySelectorAll("[data-pip-cam]").forEach((item) => {
      item.classList.toggle("is-active", item.dataset.pipCam === state.pipCameraId);
    });
    attachPipStream();
  });
});

el.pipStream?.addEventListener("load", () => {
  if (state.pipOpen) el.pipEmpty.hidden = true;
  renderExecutionGateUI();
});

el.pipStream?.addEventListener("error", () => {
  if (!state.pipOpen || state.pipLayout !== "single") return;
  cameraFailed();
  el.pipEmptyText.textContent = "Camera preview unavailable on loopback.";
  el.pipEmpty.hidden = false;
});

for (const camId of GRID_CAMERA_IDS) {
  const img = document.querySelector(`[data-grid-img="${camId}"]`);
  const empty = document.querySelector(`[data-grid-empty="${camId}"]`);
  img?.addEventListener("load", () => {
    if (empty) empty.hidden = true;
    renderExecutionGateUI();
  });
  img?.addEventListener("error", () => {
    if (state.pipOpen && state.pipLayout === "grid" && empty) {
      cameraFailed();
      empty.textContent = `${camId} unavailable`;
      empty.hidden = false;
    }
  });
}

window.addEventListener("pagehide", () => {
  if (state.holdingPhysicalExecute || state.holdingPhysicalDrag || state.execSessionId) {
    state.stage?.cancelActiveDrag("pagehide");
    void stopPhysicalExecuteHold({ keepalive: true });
  }
  void releaseLiveSessionIfIdle({ force: true, keepalive: true });
});

el.gripperSlider?.addEventListener("input", () => {
  const rad = gripperPctToRad(el.gripperSlider.value);
  state.targetJoints[5] = rad;
  if (!state.liveMirrorActive) state.currentJoints[5] = rad;
  syncVisualStage();
  schedulePlanValidation();
});

el.moveAlignBtn?.addEventListener("click", () => {
  state.targetJoints = [...state.currentJoints];
  syncVisualStage();
  schedulePlanValidation();
  showToast("Ghost snapped to current pose");
});

// Teach controls
el.teachRecordBtn?.addEventListener("click", () => {
  const tcp = state.stage?.getActiveTcpWorldPosition() || [0, 0, 0];
  const idx = state.waypoints.length + 1;
  state.waypoints.push({
    name: `Waypoint ${idx}`,
    joints: [...state.currentJoints],
    tcpSummary: `${Math.round(tcp[0] * 1000)}, ${Math.round(tcp[1] * 1000)}, ${Math.round(tcp[2] * 1000)} mm`,
  });
  state.selectedWaypoint = state.waypoints.length - 1;
  persistWaypoints();
  renderWaypoints();
  renderStatusPill();
  addLog(`Recorded Waypoint ${idx}`);
  showToast(`Recorded Waypoint ${idx}`);
});

// Home controls
el.homeGotoHomeBtn?.addEventListener("click", () => {
  if (!state.bootstrap) return;
  state.targetJoints = [...state.bootstrap.home.joints_rad];
  setActiveTab("move");
  schedulePlanValidation();
  showToast("Home pose planned — SyncRoute checking");
});

el.homeLiveBenchBtn?.addEventListener("click", async () => {
  setActiveTab("move");
  state.pipSplit = true;
  await setPipCameraOpen(true);
  if (state.liveHardwareDetected && !state.liveMirrorActive) {
    await setLiveMirror(true);
  }
});

// Viewpoint cycling
function cycleViewpoint() {
  const preset = state.stage?.cycleCameraPreset();
  if (preset) {
    if (el.topViewLabel) el.topViewLabel.textContent = VIEW_LABELS[preset] || `View · ${preset}`;
    showToast(VIEW_LABELS[preset] || preset);
  }
}

el.topViewBtn?.addEventListener("click", cycleViewpoint);
el.btnCameraCycle?.addEventListener("click", cycleViewpoint);

// Bottom-left quick action pills
el.btnJointsHud?.addEventListener("click", () => {
  const open = el.jointHudPopover.hidden;
  el.jointHudPopover.hidden = !open;
  el.btnJointsHud.classList.toggle("is-active", open);
  el.btnJointsHud.setAttribute("aria-pressed", String(open));
  renderTelemetryReadouts();
});

el.btnBrake?.addEventListener("click", () => {
  state.braked = !state.braked;
  if (state.braked) {
    state.stage?.cancelActiveDrag("brake");
    state.liveDragArmed = false;
    if (el.chkLiveDragArm) el.chkLiveDragArm.checked = false;
    stopHoldMove();
  }
  el.btnBrake.classList.toggle("is-braked", state.braked);
  el.btnBrake.setAttribute("aria-pressed", String(state.braked));
  addLog(state.braked ? "Brake engaged (preview halted)" : "Brake released");
  showToast(state.braked ? "Preview braked" : "Brake released");
  renderExecutionGateUI();
  renderStatusPill();
});

el.btnHomePose?.addEventListener("click", () => {
  if (!state.bootstrap) return;
  state.targetJoints = [...state.bootstrap.home.joints_rad];
  state.stage?.setCameraPreset("hero", true);
  if (el.topViewLabel) el.topViewLabel.textContent = VIEW_LABELS.hero;
  syncVisualStage();
  schedulePlanValidation();
  showToast("Home pose planned");
});

// Dock right-side controls
el.dockTeachToggle?.addEventListener("click", () => {
  void setLiveMirror(!state.liveMirrorActive);
});

el.dockSpeedBtn?.addEventListener("click", () => {
  const idx = (SPEED_STEPS.indexOf(state.speedPercent) + 1) % SPEED_STEPS.length;
  state.speedPercent = SPEED_STEPS[idx];
  el.dockSpeedText.textContent = `${state.speedPercent}%`;
  el.speedFill.style.width = `${state.speedPercent}%`;
  schedulePlanValidation(state.lastPlan.requested_tcp_xyz_m);
  showToast(`Preview speed ${state.speedPercent}%`);
});

el.dockLogBtn?.addEventListener("click", () => {
  const open = el.logPopover.hidden;
  el.logPopover.hidden = !open;
  el.alertsPopover.hidden = true;
  el.dockLogBtn.setAttribute("aria-expanded", String(open));
  el.dockAlertsBtn.setAttribute("aria-expanded", "false");
});

el.dockAlertsBtn?.addEventListener("click", () => {
  const open = el.alertsPopover.hidden;
  el.alertsPopover.hidden = !open;
  el.logPopover.hidden = true;
  el.dockAlertsBtn.setAttribute("aria-expanded", String(open));
  el.dockLogBtn.setAttribute("aria-expanded", "false");
});

document.querySelector("#close-log-btn")?.addEventListener("click", () => {
  el.logPopover.hidden = true;
  el.dockLogBtn.setAttribute("aria-expanded", "false");
});

document.querySelector("#close-alerts-btn")?.addEventListener("click", () => {
  el.alertsPopover.hidden = true;
  el.dockAlertsBtn.setAttribute("aria-expanded", "false");
});

// Escape always triggers E-STOP; Spacebar previews in Sim mode ONLY (never energizes hardware!)
document.addEventListener("keydown", (event) => {
  if (event.code === "Escape") {
    state.stage?.cancelActiveDrag("escape");
    if (state.executionMode === "live" || isLiveExecutionActive() || state.holdingMove) {
      event.preventDefault();
      void triggerEmergencyStop();
    }
    return;
  }
  if (
    event.repeat
    || state.tab === "home"
    || state.executionMode === "live"
    || event.target instanceof HTMLInputElement
    || event.target instanceof HTMLSelectElement
    || event.target instanceof HTMLTextAreaElement
  ) {
    return;
  }
  if (event.code === "Space") {
    event.preventDefault();
    startHoldMove({ allowLive: false });
  }
});

document.addEventListener("keyup", (event) => {
  if (event.code === "Space") stopHoldMove();
});

async function refreshVisionStatus({ probe = false } = {}) {
  if (!el.visionAdaptLabel) return;
  try {
    const url = probe ? "/api/pendant/vision?probe=1" : "/api/pendant/vision";
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    if (!data.calibration_loaded) {
      el.visionAdaptLabel.textContent = "Vision · Uncal";
      return;
    }
    const rmse = typeof data.loo_3d_rmse_mm === "number" ? `${data.loo_3d_rmse_mm.toFixed(1)}mm` : "ok";
    const st = data.status || "CALIBRATED_IDLE";
    if (st === "CAMERA_SHIFTED" || st === "BOARD_SHIFTED") {
      el.visionAdaptLabel.textContent = `Vision · ${st === "CAMERA_SHIFTED" ? "Cam Drift!" : "Board Drift!"}`;
      if (probe) showToast(data.vision_health?.recommended_action || "Camera or board shifted — recalibrate");
    } else if (st === "LIGHTING_SHIFTED") {
      el.visionAdaptLabel.textContent = `Vision · Light Adapted (${rmse})`;
      if (probe) showToast("Lighting shift detected — adaptive photometry active");
    } else if (st === "GREEN") {
      const n = Array.isArray(data.detected_pieces) ? data.detected_pieces.length : 0;
      el.visionAdaptLabel.textContent = `Vision · OK (${rmse}${n ? ` · ${n} pcs` : ""})`;
      if (probe) showToast(`Vision nominal (${rmse}), synced ${n} pieces`);
    } else {
      el.visionAdaptLabel.textContent = `Vision · ${rmse}`;
      if (probe && data.note) showToast(data.note);
    }
    if (Array.isArray(data.detected_pieces)) {
      state.stage?.setDetectedPieces(data.detected_pieces);
    }
  } catch {
    // Non-fatal display badge
  }
}

el.visionAdaptChip?.addEventListener("click", () => {
  void refreshVisionStatus({ probe: true });
});

init().then(() => refreshVisionStatus({ probe: false })).catch((error) => {
  addLog(`Init failed: ${error.message || error}`);
  showToast(`Pendant error: ${error.message || error}`);
});
