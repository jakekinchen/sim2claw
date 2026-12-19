const JOINT_COLORS = [
  "#2dd4bf", // shoulder_pan
  "#f59e0b", // shoulder_lift
  "#a78bfa", // elbow_flex
  "#38bdf8", // wrist_flex
  "#fb7185", // wrist_roll
  "#4ade80", // gripper
];

const JOINT_SHORT = ["pan", "lift", "elb", "wflx", "wrol", "jaw"];

const state = {
  proof: null,
  playing: false,
  speedIndex: 1,
  speeds: [0.5, 1, 2],
  syncing: false,
  variant: "measured_state",
  activeJoints: [0, 1, 2, 5],
  scrubbingResidual: false,
};

const physical = document.querySelector("#physical-video");
const simulator = document.querySelector("#simulator-video");
const playToggle = document.querySelector("#play-toggle");
const scrubber = document.querySelector("#scrubber");
const playhead = document.querySelector("#playhead");
const timecode = document.querySelector("#timecode");
const sampleNumber = document.querySelector("#sample-number");
const markerLayer = document.querySelector("#marker-layer");
const divergenceBand = document.querySelector("#divergence-band");
const speedToggle = document.querySelector("#speed-toggle");
const pawnCanvas = document.querySelector("#pawn-track-canvas");
const residualCanvas = document.querySelector("#residual-canvas");
const jointChips = document.querySelector("#joint-chips");
const hudAxes = document.querySelector("#hud-axes");
const hudRmsNow = document.querySelector("#hud-rms-now");
const hudClipRms = document.querySelector("#hud-clip-rms");
const hudClipMax = document.querySelector("#hud-clip-max");
const hudEeRms = document.querySelector("#hud-ee-rms");
const hudPhaseNow = document.querySelector("#hud-phase-now");
const residualProofBadge = document.querySelector("#residual-proof-badge");
const pawnXyzNow = document.querySelector("#pawn-xyz-now");
const pawnDxyNow = document.querySelector("#pawn-dxy-now");
const pawnTiltNow = document.querySelector("#pawn-tilt-now");

function formatTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const minutes = Math.floor(safe / 60);
  const remainder = safe - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${remainder.toFixed(2).padStart(5, "0")}`;
}

function frameFromTime(seconds) {
  if (!state.proof) return 0;
  return Math.min(
    state.proof.timeline.frame_count - 1,
    Math.max(0, Math.round(seconds * state.proof.timeline.fps)),
  );
}

function progressColor(t) {
  const u = Math.max(0, Math.min(1, Number(t) || 0));
  if (u <= 0.5) {
    const k = u * 2;
    const r = Math.round(79 + (126 - 79) * k);
    const g = Math.round(98 + (178 - 98) * k);
    const b = Math.round(232 + (255 - 232) * k);
    return `rgb(${r},${g},${b})`;
  }
  const k = (u - 0.5) * 2;
  const r = Math.round(126 + (238 - 126) * k);
  const g = Math.round(178 + (248 - 178) * k);
  return `rgb(${r},${g},255)`;
}

function sizeCanvas(canvas) {
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(200, Math.round(rect.width || 480));
  const cssH = Math.max(160, Math.round(rect.height || 224));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function drawUnavailableCanvas(canvas, message) {
  const sized = sizeCanvas(canvas);
  if (!sized) return;
  const { ctx, w, h } = sized;
  ctx.fillStyle = "#0b0e13";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#8c9bb2";
  ctx.font = '600 11px ui-monospace, "SFMono-Regular", Menlo, monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(message, w / 2, h / 2);
}

function drawPawnTrack(frame) {
  const diag = state.proof?.diagnostics;
  if (!diag?.available || !Array.isArray(diag.sim_pawn_xyz_mm) || !diag.sim_pawn_xyz_mm.length) {
    drawUnavailableCanvas(pawnCanvas, "Per-sample MuJoCo pawn trace unavailable");
    if (pawnXyzNow) pawnXyzNow.textContent = "—";
    if (pawnDxyNow) pawnDxyNow.textContent = "—";
    if (pawnTiltNow) pawnTiltNow.textContent = "—";
    return;
  }
  const pts = diag.sim_pawn_xyz_mm;
  const tilts = diag.sim_pawn_tilt_deg || [];
  const idx = Math.max(0, Math.min(pts.length - 1, frame));
  const p0 = pts[0];
  const cur = pts[idx];
  const dxy = Math.hypot(cur[0] - p0[0], cur[1] - p0[1]);
  if (pawnXyzNow) {
    pawnXyzNow.textContent = `${cur[0].toFixed(1)}, ${cur[1].toFixed(1)}, ${cur[2].toFixed(1)} mm`;
  }
  if (pawnDxyNow) pawnDxyNow.textContent = `${dxy.toFixed(1)} mm`;
  if (pawnTiltNow) {
    const tiltVal = Number(tilts[idx]);
    pawnTiltNow.textContent = Number.isFinite(tiltVal) ? `${tiltVal.toFixed(1)}°` : "—";
  }

  const sized = sizeCanvas(pawnCanvas);
  if (!sized) return;
  const { ctx, w, h } = sized;
  ctx.fillStyle = "#0b0e13";
  ctx.fillRect(0, 0, w, h);

  // Relative to starting pawn square in mm so axes are immediately legible
  const rel = pts.map(([x, y, z]) => [x - p0[0], y - p0[1], z - p0[2]]);
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const [x, y, z] of rel) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const padXY = Math.max(24, Math.max(maxX - minX, maxY - minY) * 0.25);
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const spanXY = Math.max(60, Math.max(maxX - minX, maxY - minY) + padXY * 2);
  const xMin = cx - spanXY * 0.5;
  const xMax = cx + spanXY * 0.5;
  const yMin = cy - spanXY * 0.5;
  const yMax = cy + spanXY * 0.5;
  const zMin = Math.min(-10, minZ - 8);
  const zMax = Math.max(zMin + 40, maxZ + 12);

  const splitX = Math.round(w * 0.48);
  ctx.strokeStyle = "#1d2532";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(splitX + 0.5, 8);
  ctx.lineTo(splitX + 0.5, h - 8);
  ctx.stroke();

  // --- Left: Isometric 3D view (MuJoCo Z-up) ---
  ctx.fillStyle = "#9bb0ca";
  ctx.font = '600 10px ui-monospace, "SFMono-Regular", Menlo, monospace';
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("3D view (Δ from start, mm)", 10, 8);

  const az = (-38 * Math.PI) / 180;
  const el = (24 * Math.PI) / 180;
  const ca = Math.cos(az);
  const sa = Math.sin(az);
  const ce = Math.cos(el);
  const se = Math.sin(el);
  const boxX0 = 14;
  const boxY0 = 26;
  const boxW = splitX - 28;
  const boxH = h - 42;
  const proj3d = (x, y, z) => {
    const nx = (x - xMin) / (xMax - xMin) - 0.5;
    const ny = (y - yMin) / (yMax - yMin) - 0.5;
    const nz = (z - zMin) / (zMax - zMin) - 0.5;
    const rx = ca * nx - sa * ny;
    const ry = sa * nx + ca * ny;
    return [
      boxX0 + boxW * (0.5 + 0.58 * rx),
      boxY0 + boxH * (0.54 - 0.58 * (se * ry + ce * nz)),
    ];
  };

  const corners = [
    proj3d(xMin, yMin, zMin), proj3d(xMax, yMin, zMin),
    proj3d(xMax, yMax, zMin), proj3d(xMin, yMax, zMin),
    proj3d(xMin, yMin, zMax), proj3d(xMax, yMin, zMax),
    proj3d(xMax, yMax, zMax), proj3d(xMin, yMax, zMax),
  ];
  ctx.strokeStyle = "#222b3a";
  ctx.lineWidth = 1;
  for (const [a, b] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]) {
    ctx.beginPath();
    ctx.moveTo(corners[a][0], corners[a][1]);
    ctx.lineTo(corners[b][0], corners[b][1]);
    ctx.stroke();
  }
  ctx.fillStyle = "#7a8da6";
  ctx.font = '500 9px ui-monospace, "SFMono-Regular", Menlo, monospace';
  ctx.fillText("ΔX", corners[0][0] - 4, corners[0][1] + 3);
  ctx.fillText("ΔY", corners[2][0] - 8, corners[2][1] + 3);
  let topRightCorner = 4;
  for (let c = 5; c < 8; c += 1) {
    if (corners[c][0] > corners[topRightCorner][0]) topRightCorner = c;
  }
  ctx.fillText("Z up", Math.min(splitX - 28, corners[topRightCorner][0] + 4), corners[topRightCorner][1]);

  // Full faint track + colored active trail up to current sample
  ctx.strokeStyle = "rgba(116, 138, 178, 0.25)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  rel.forEach(([x, y, z], i) => {
    const [sx, sy] = proj3d(x, y, z);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
  ctx.stroke();

  const stride = Math.max(1, Math.floor(rel.length / 180));
  for (let i = stride; i <= idx; i += stride) {
    const [x0, y0] = proj3d(rel[i - stride][0], rel[i - stride][1], rel[i - stride][2]);
    const [x1, y1] = proj3d(rel[i][0], rel[i][1], rel[i][2]);
    ctx.strokeStyle = progressColor(i / Math.max(1, rel.length - 1));
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
  const [cur3x, cur3y] = proj3d(rel[idx][0], rel[idx][1], rel[idx][2]);
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#3554a6";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(cur3x, cur3y, 4.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // --- Right: Orthographic Top View X-Y (mm) ---
  const tx0 = splitX + 42;
  const ty0 = 28;
  const tw = Math.max(60, w - tx0 - 14);
  const th = Math.max(60, h - ty0 - 28);
  ctx.fillStyle = "#9bb0ca";
  ctx.font = '600 10px ui-monospace, "SFMono-Regular", Menlo, monospace';
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("Top view X–Y (mm)", splitX + 10, 8);

  const halfY = spanXY * 0.5;
  const halfX = halfY * (tw / Math.max(1, th));
  const vx0 = cx - halfX;
  const vx1 = cx + halfX;
  const vy0 = cy - halfY;
  const vy1 = cy + halfY;
  const projTop = (x, y) => [
    tx0 + ((x - vx0) / (vx1 - vx0)) * tw,
    ty0 + (1 - (y - vy0) / (vy1 - vy0)) * th,
  ];

  ctx.fillStyle = "#0f141d";
  ctx.fillRect(tx0, ty0, tw, th);
  ctx.strokeStyle = "#243044";
  ctx.strokeRect(tx0 + 0.5, ty0 + 0.5, tw - 1, th - 1);

  ctx.font = '500 9px ui-monospace, "SFMono-Regular", Menlo, monospace';
  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const gx = tx0 + frac * tw;
    const gy = ty0 + frac * th;
    if (frac > 0 && frac < 1) {
      ctx.strokeStyle = "#192231";
      ctx.beginPath();
      ctx.moveTo(gx, ty0);
      ctx.lineTo(gx, ty0 + th);
      ctx.moveTo(tx0, gy);
      ctx.lineTo(tx0 + tw, gy);
      ctx.stroke();
    }
    if (frac === 0 || frac === 0.5 || frac === 1) {
      const xv = Math.round(vx0 + frac * (vx1 - vx0));
      const yv = Math.round(vy1 - frac * (vy1 - vy0));
      ctx.fillStyle = "#7a8da6";
      ctx.textAlign = frac === 0 ? "left" : frac === 1 ? "right" : "center";
      ctx.textBaseline = "top";
      ctx.fillText(String(xv), gx, ty0 + th + 4);
      ctx.textAlign = "right";
      ctx.textBaseline = frac === 0 ? "top" : frac === 1 ? "bottom" : "middle";
      ctx.fillText(String(yv), tx0 - 5, gy);
    }
  }
  ctx.fillStyle = "#8a9cb6";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("ΔX (mm)", tx0 + tw / 2, h - 2);

  // Full faint path
  ctx.strokeStyle = "rgba(116, 138, 178, 0.28)";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  rel.forEach(([x, y], i) => {
    const [sx, sy] = projTop(x, y);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
  ctx.stroke();

  // Gradient active path up to playhead
  for (let i = stride; i <= idx; i += stride) {
    const [x0, y0] = projTop(rel[i - stride][0], rel[i - stride][1]);
    const [x1, y1] = projTop(rel[i][0], rel[i][1]);
    ctx.strokeStyle = progressColor(i / Math.max(1, rel.length - 1));
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }

  // Mark key causal samples on the top-down path (contact & divergence split)
  const variant = state.proof?.variants?.[state.variant];
  for (const marker of variant?.markers || []) {
    const ms = Math.max(0, Math.min(rel.length - 1, Number(marker.sample) || 0));
    const [mx, my] = projTop(rel[ms][0], rel[ms][1]);
    ctx.fillStyle = marker.tone === "divergence" ? "#f59e0b" : "#38bdf8";
    ctx.beginPath();
    ctx.arc(mx, my, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Current pawn dot
  const [ctX, ctY] = projTop(rel[idx][0], rel[idx][1]);
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#3554a6";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(ctX, ctY, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function drawResidualChart(frame) {
  const diag = state.proof?.diagnostics;
  if (!diag?.available || !Array.isArray(diag.signed_joint_residuals_deg)) {
    drawUnavailableCanvas(residualCanvas, "Per-sample joint residual trace unavailable");
    if (hudAxes) hudAxes.replaceChildren();
    if (hudRmsNow) hudRmsNow.textContent = "—";
    if (hudClipRms) hudClipRms.textContent = "—";
    if (hudClipMax) hudClipMax.textContent = "—";
    if (hudEeRms) hudEeRms.textContent = "—";
    if (hudPhaseNow) hudPhaseNow.textContent = "—";
    return;
  }

  const series = diag.signed_joint_residuals_deg;
  const rmsArr = diag.joint_rms_deg || [];
  const times = diag.sample_times_s || [];
  const n = rmsArr.length;
  const idx = Math.max(0, Math.min(n - 1, frame));

  // Update right-hand live & clip KPI HUD
  if (hudAxes) {
    hudAxes.replaceChildren(...state.activeJoints.map((ji) => {
      const val = Number(series[ji]?.[idx] ?? 0);
      const row = document.createElement("div");
      row.className = "hud-axis-row";
      const name = document.createElement("span");
      name.className = "hud-axis-name";
      const dot = document.createElement("i");
      dot.style.background = JOINT_COLORS[ji % JOINT_COLORS.length];
      name.append(dot, `Δ${JOINT_SHORT[ji] || `j${ji}`}`);
      const num = document.createElement("span");
      num.className = "hud-axis-val";
      num.textContent = `${val >= 0 ? "+" : ""}${val.toFixed(2)}`;
      row.append(name, num);
      return row;
    }));
  }
  const rmsNow = Number(rmsArr[idx] ?? 0);
  if (hudRmsNow) {
    hudRmsNow.textContent = `${rmsNow.toFixed(2)}°`;
    hudRmsNow.classList.toggle("is-ok", rmsNow < 0.75);
    hudRmsNow.classList.toggle("is-warn", rmsNow >= 0.75 && rmsNow < 1.5);
  }
  const summary = diag.summary || {};
  if (hudClipRms) hudClipRms.textContent = `${Number(summary.clip_joint_rms_deg || 0).toFixed(2)}°`;
  if (hudClipMax) hudClipMax.textContent = `${Number(summary.clip_max_abs_joint_deg || 0).toFixed(2)}°`;
  if (hudEeRms) hudEeRms.textContent = `${Number(summary.end_effector_rms_mm || 0).toFixed(2)} mm`;
  if (hudPhaseNow) {
    const activeWin = (diag.phase_windows || []).find(
      (win) => idx >= Number(win.samples?.[0]) && idx <= Number(win.samples?.[1]),
    );
    hudPhaseNow.textContent = activeWin ? activeWin.label : idx < 228 ? "Pre-contact" : "Post-lift";
  }

  const sized = sizeCanvas(residualCanvas);
  if (!sized) return;
  const { ctx, w, h } = sized;
  ctx.fillStyle = "#0b0e13";
  ctx.fillRect(0, 0, w, h);

  const padL = 42;
  const padR = 12;
  const padT = 14;
  const padB = 26;
  const plotW = Math.max(60, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  // Symmetric Y range across active joints and ±RMS envelope
  let peak = 1.0;
  for (const v of rmsArr) {
    if (Math.abs(v) > peak) peak = Math.abs(v);
  }
  for (const ji of state.activeJoints) {
    for (const v of series[ji] || []) {
      if (Math.abs(v) > peak) peak = Math.abs(v);
    }
  }
  const step = peak <= 3 ? 1 : peak <= 10 ? 2 : 5;
  const yLim = Math.ceil((peak * 1.15) / step) * step;

  const xOf = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const yOf = (val) => padT + plotH * 0.5 * (1 - Math.max(-yLim, Math.min(yLim, val)) / yLim);

  // Shaded phase windows behind traces
  const phaseFills = {
    contact: "rgba(56, 139, 253, 0.22)",
    divergence: "rgba(230, 161, 44, 0.22)",
    lift: "rgba(45, 212, 191, 0.16)",
  };
  for (const win of diag.phase_windows || []) {
    const s0 = Math.max(0, Math.min(n - 1, Number(win.samples?.[0]) || 0));
    const s1 = Math.max(s0, Math.min(n - 1, Number(win.samples?.[1]) || s0));
    const x1 = xOf(s0);
    const x2 = xOf(s1);
    ctx.fillStyle = phaseFills[win.tone] || "rgba(53, 84, 166, 0.2)";
    ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
  }

  // Horizontal gridlines + signed degree ticks
  ctx.font = '500 9.5px ui-monospace, "SFMono-Regular", Menlo, monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const frac of [1, 0.5, 0, -0.5, -1]) {
    const v = yLim * frac;
    const yp = Math.round(yOf(v)) + 0.5;
    ctx.strokeStyle = frac === 0 ? "#3c4960" : "#1c2330";
    ctx.lineWidth = frac === 0 ? 1.2 : 1;
    ctx.beginPath();
    ctx.moveTo(padL, yp);
    ctx.lineTo(padL + plotW, yp);
    ctx.stroke();
    ctx.fillStyle = "#8a9cb6";
    const lbl = frac === 0 ? "0°" : `${v > 0 ? "+" : ""}${v.toFixed(0)}°`;
    ctx.fillText(lbl, padL - 6, yp);
  }

  // ±Joint RMS translucent envelope band around 0
  if (n >= 2) {
    ctx.fillStyle = "rgba(162, 52, 68, 0.30)";
    ctx.beginPath();
    for (let i = 0; i < n; i += 1) {
      const x = xOf(i);
      const y = yOf(rmsArr[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = n - 1; i >= 0; i -= 1) {
      ctx.lineTo(xOf(i), yOf(-rmsArr[i]));
    }
    ctx.closePath();
    ctx.fill();
  }

  // Signed per-joint residual curves (dim future, bright past up to playhead)
  for (const ji of state.activeJoints) {
    const arr = series[ji];
    if (!arr || arr.length !== n) continue;
    const col = JOINT_COLORS[ji % JOINT_COLORS.length];

    ctx.save();
    ctx.globalAlpha = 0.28;
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let i = 0; i < n; i += 1) {
      const x = xOf(i);
      const y = yOf(arr[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();

    if (idx >= 1) {
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i <= idx; i += 1) {
        const x = xOf(i);
        const y = yOf(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    const px = xOf(idx);
    const py = yOf(arr[idx]);
    ctx.fillStyle = col;
    ctx.strokeStyle = "#0b0e13";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(px, py, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Crisp synchronized vertical playhead
  const xNow = xOf(idx);
  ctx.strokeStyle = "#f8fafc";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(xNow, padT);
  ctx.lineTo(xNow, padT + plotH);
  ctx.stroke();

  // Time axis labels
  const tEnd = Number(times[n - 1] ?? (n - 1) / (state.proof?.timeline?.fps || 20));
  ctx.fillStyle = "#7a8da6";
  ctx.font = '500 9.5px ui-monospace, "SFMono-Regular", Menlo, monospace';
  ctx.textBaseline = "top";
  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const gx = padL + frac * plotW;
    ctx.textAlign = frac === 0 ? "left" : frac === 1 ? "right" : "center";
    ctx.fillText(`${(frac * tEnd).toFixed(0)}s`, gx, padT + plotH + 4);
  }
}

function renderJointChips() {
  const diag = state.proof?.diagnostics;
  if (!jointChips || !diag?.available) return;
  const names = diag.joint_names || JOINT_SHORT;
  jointChips.replaceChildren(...names.map((name, ji) => {
    const btn = document.createElement("button");
    btn.type = "button";
    const active = state.activeJoints.includes(ji);
    btn.className = `joint-chip${active ? " is-active" : ""}`;
    btn.setAttribute("aria-pressed", String(active));
    btn.title = name;
    const dot = document.createElement("i");
    dot.style.background = JOINT_COLORS[ji % JOINT_COLORS.length];
    btn.append(dot, JOINT_SHORT[ji] || name);
    btn.addEventListener("click", () => {
      if (state.activeJoints.includes(ji)) {
        if (state.activeJoints.length > 1) {
          state.activeJoints = state.activeJoints.filter((item) => item !== ji);
        }
      } else {
        state.activeJoints = [...state.activeJoints, ji].sort((a, b) => a - b);
      }
      renderJointChips();
      drawResidualChart(frameFromTime(physical.currentTime));
    });
    return btn;
  }));
}

function renderPlayhead() {
  if (!state.proof) return;
  const frame = frameFromTime(physical.currentTime);
  const percent = frame / (state.proof.timeline.frame_count - 1) * 100;
  scrubber.value = String(frame);
  playhead.style.left = `${percent}%`;
  sampleNumber.textContent = String(frame);
  timecode.textContent = formatTime(frame / state.proof.timeline.fps);
  drawPawnTrack(frame);
  drawResidualChart(frame);
}

function synchronize(force = false) {
  if (state.syncing || !state.proof) return;
  const delta = simulator.currentTime - physical.currentTime;
  if (force || Math.abs(delta) > 0.04) {
    state.syncing = true;
    simulator.currentTime = physical.currentTime;
    state.syncing = false;
  }
}

async function setPlaying(next) {
  state.playing = Boolean(next);
  playToggle.classList.toggle("is-playing", state.playing);
  playToggle.querySelector("span").textContent = state.playing ? "Pause both" : "Play both";
  playToggle.setAttribute("aria-label", state.playing ? "Pause both videos" : "Play both videos");
  if (state.playing) {
    synchronize(true);
    try {
      await Promise.all([physical.play(), simulator.play()]);
    } catch {
      state.playing = false;
      playToggle.classList.remove("is-playing");
      playToggle.querySelector("span").textContent = "Play both";
    }
  } else {
    physical.pause();
    simulator.pause();
  }
}

function seekFrame(frame) {
  if (!state.proof) return;
  const next = Math.min(
    state.proof.timeline.frame_count - 1,
    Math.max(0, Number(frame) || 0),
  );
  const seconds = next / state.proof.timeline.fps;
  physical.currentTime = seconds;
  simulator.currentTime = seconds;
  renderPlayhead();
}

function renderProof(proof) {
  state.proof = proof;
  physical.src = proof.media.physical.url;
  renderJointChips();
  applyVariant(proof.default_variant || "measured_state");
}

function applyVariant(variantId) {
  if (!state.proof) return;
  const proof = state.proof;
  const variant = proof.variants?.[variantId];
  if (!variant) return;
  const wasPlaying = state.playing;
  const currentFrame = frameFromTime(physical.currentTime);
  state.variant = variantId;
  simulator.src = variant.simulator.url;
  simulator.currentTime = currentFrame / proof.timeline.fps;
  document.querySelector("#artifact-id").textContent =
    variant.artifact_sha256.slice(0, 16);
  document.querySelector("#simulator-subtitle").textContent = variant.subtitle;
  if (residualProofBadge && variant.proof_badge) {
    residualProofBadge.textContent = variant.proof_badge;
  }
  document.querySelectorAll("[data-variant]").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.variant === variantId);
  });

  const start = variant.registered_planar_endpoints.initial.pixel_error;
  const finish = variant.registered_planar_endpoints.terminal.pixel_error;
  document.querySelector("#start-error").textContent = `${start.toFixed(2)} px`;
  document.querySelector("#finish-error").textContent = `${finish.toFixed(2)} px`;
  document.querySelector("#split-time").textContent =
    `${variant.divergence_boundary.seconds[0].toFixed(2)}–${variant.divergence_boundary.seconds[1].toFixed(2)} s`;
  document.querySelector("#interpretation-copy").textContent =
    variant.registered_planar_endpoints.interpretation;

  const denominator = proof.timeline.frame_count - 1;
  const [startSample, endSample] = variant.divergence_boundary.sample_interval;
  divergenceBand.style.left = `${startSample / denominator * 100}%`;
  divergenceBand.style.width = `${(endSample - startSample) / denominator * 100}%`;
  document.querySelector("#band-label").textContent =
    `causal split: samples ${startSample}–${endSample}`;
  markerLayer.replaceChildren(...variant.markers.map((marker) => {
    const element = document.createElement("i");
    element.className = `marker ${marker.tone}`;
    element.style.left = `${marker.sample / denominator * 100}%`;
    element.dataset.label = `${marker.sample} · ${marker.label}`;
    return element;
  }));
  renderPlayhead();
  if (wasPlaying) {
    simulator.addEventListener("canplay", () => setPlaying(true), { once: true });
  }
}

async function loadProof() {
  try {
    const response = await fetch("/api/visible-divergence", { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok || !payload.available) {
      throw new Error(payload.error || "Receipt did not verify");
    }
    renderProof(payload);
  } catch (error) {
    document.querySelector("#comparison").hidden = true;
    document.querySelector(".transport").hidden = true;
    const deck = document.querySelector("#diagnostics-deck");
    if (deck) deck.hidden = true;
    document.querySelector("#unavailable").hidden = false;
    document.querySelector("#unavailable-detail").textContent = String(error.message || error);
  }
}

playToggle.addEventListener("click", () => setPlaying(!state.playing));
document.querySelector("#step-back").addEventListener("click", () => {
  setPlaying(false);
  seekFrame(frameFromTime(physical.currentTime) - 1);
});
document.querySelector("#step-forward").addEventListener("click", () => {
  setPlaying(false);
  seekFrame(frameFromTime(physical.currentTime) + 1);
});
document.querySelector("#jump-divergence").addEventListener("click", () => {
  setPlaying(false);
  const boundary = state.proof?.variants?.[state.variant]?.divergence_boundary;
  seekFrame(boundary?.sample_interval[0] || 0);
});
document.querySelectorAll("[data-variant]").forEach((button) => {
  button.addEventListener("click", () => {
    setPlaying(false);
    applyVariant(button.dataset.variant);
  });
});
scrubber.addEventListener("input", () => {
  setPlaying(false);
  seekFrame(Number(scrubber.value));
});
speedToggle.addEventListener("click", () => {
  state.speedIndex = (state.speedIndex + 1) % state.speeds.length;
  const speed = state.speeds[state.speedIndex];
  physical.playbackRate = speed;
  simulator.playbackRate = speed;
  speedToggle.textContent = `${speed}×`;
});
physical.addEventListener("timeupdate", () => {
  synchronize();
  renderPlayhead();
});
physical.addEventListener("ended", () => setPlaying(false));
simulator.addEventListener("seeking", () => renderPlayhead());

function scrubResidualFromPointer(event) {
  if (!state.proof || !residualCanvas) return;
  const rect = residualCanvas.getBoundingClientRect();
  const padL = 42;
  const padR = 12;
  const plotW = Math.max(1, rect.width - padL - padR);
  const frac = Math.max(0, Math.min(1, (event.clientX - rect.left - padL) / plotW));
  seekFrame(Math.round(frac * (state.proof.timeline.frame_count - 1)));
}

if (residualCanvas) {
  residualCanvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    setPlaying(false);
    state.scrubbingResidual = true;
    residualCanvas.setPointerCapture(event.pointerId);
    scrubResidualFromPointer(event);
  });
  residualCanvas.addEventListener("pointermove", (event) => {
    if (!state.scrubbingResidual) return;
    scrubResidualFromPointer(event);
  });
  const endScrub = (event) => {
    if (!state.scrubbingResidual) return;
    state.scrubbingResidual = false;
    if (residualCanvas.hasPointerCapture(event.pointerId)) {
      residualCanvas.releasePointerCapture(event.pointerId);
    }
  };
  residualCanvas.addEventListener("pointerup", endScrub);
  residualCanvas.addEventListener("pointercancel", endScrub);
}

window.addEventListener("resize", () => {
  if (state.proof) renderPlayhead();
});
document.addEventListener("keydown", (event) => {
  if (event.target instanceof HTMLInputElement || event.target instanceof HTMLButtonElement) return;
  if (event.code === "Space") {
    event.preventDefault();
    setPlaying(!state.playing);
  } else if (event.code === "ArrowLeft") {
    seekFrame(frameFromTime(physical.currentTime) - 1);
  } else if (event.code === "ArrowRight") {
    seekFrame(frameFromTime(physical.currentTime) + 1);
  }
});

loadProof();
