import * as THREE from "./vendor/three/three.module.min.js";
import { OrbitControls } from "./vendor/three/addons/controls/OrbitControls.js";
import { STLLoader } from "./vendor/three/addons/loaders/STLLoader.js";
import { WXYZ, primitiveGeometry } from "./scene_adapter.js";

const STUDIO_BG = 0xf2f4f2;

const AXIS_META = [
  { axis: "x", index: 0, label: "X", color: "#ea4335", hex: 0xea4335, dir: new THREE.Vector3(1, 0, 0) },
  { axis: "y", index: 1, label: "Y", color: "#22a055", hex: 0x22a055, dir: new THREE.Vector3(0, 1, 0) },
  { axis: "z", index: 2, label: "Z", color: "#2563eb", hex: 0x2563eb, dir: new THREE.Vector3(0, 0, 1) },
];

const IGNORED_WORKCELL_BODIES = new Set([
  "world",
  "photo_background",
  "scene_target",
  "studio_overview_target",
  "studio_left_target",
  "studio_right_target",
  "studio_mug_target",
  "antler_mug",
]);

function createStudioGridTexture() {
  const size = 1024;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#f2f4f2";
  ctx.fillRect(0, 0, size, size);

  const cells = 16;
  const step = size / cells;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i <= cells; i += 1) {
    const p = Math.round(i * step) + 0.5;
    ctx.moveTo(p, 0);
    ctx.lineTo(p, size);
    ctx.moveTo(0, p);
    ctx.lineTo(size, p);
  }
  ctx.stroke();

  const grad = ctx.createRadialGradient(
    size / 2,
    size / 2,
    size * 0.14,
    size / 2,
    size / 2,
    size * 0.49,
  );
  grad.addColorStop(0, "rgba(242, 244, 242, 0)");
  grad.addColorStop(0.7, "rgba(242, 244, 242, 0.35)");
  grad.addColorStop(1, "rgba(242, 244, 242, 1)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function createCharucoTexture() {
  const w = 1024;
  const h = 768;
  const cols = 7;
  const rows = 5;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const pad = 28;
  const cw = (w - pad * 2) / cols;
  const ch = (h - pad * 2) / rows;
  let markerId = 1;

  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const x = pad + c * cw;
      const y = pad + r * ch;
      if ((r + c) % 2 === 0) {
        ctx.fillStyle = "#16191d";
        ctx.fillRect(x, y, cw + 0.5, ch + 0.5);
      } else {
        const inset = Math.min(cw, ch) * 0.16;
        const mw = cw - inset * 2;
        const mh = ch - inset * 2;
        ctx.fillStyle = "#16191d";
        ctx.fillRect(x + inset, y + inset, mw, mh);
        const cells = 6;
        const bw = mw / cells;
        const bh = mh / cells;
        let seed = (markerId * 2654435761) >>> 0;
        markerId += 1;
        for (let mr = 1; mr < cells - 1; mr += 1) {
          for (let mc = 1; mc < cells - 1; mc += 1) {
            seed = (seed * 1664525 + 1013904223) >>> 0;
            if ((seed >>> 29) & 1) {
              ctx.fillStyle = "#ffffff";
              ctx.fillRect(
                x + inset + mc * bw + 0.3,
                y + inset + mr * bh + 0.3,
                bw - 0.6,
                bh - 0.6,
              );
            }
          }
        }
      }
    }
  }

  ctx.strokeStyle = "rgba(22, 25, 29, 0.14)";
  ctx.lineWidth = 4;
  ctx.strokeRect(4, 4, w - 8, h - 8);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function createAxisBadgeTexture(letter, bgColor) {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  ctx.shadowColor = "rgba(15, 23, 42, 0.22)";
  ctx.shadowBlur = 12;
  ctx.shadowOffsetY = 4;
  ctx.fillStyle = bgColor;
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, 46, 0, Math.PI * 2);
  ctx.fill();

  ctx.shadowColor = "transparent";
  ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
  ctx.lineWidth = 4;
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.font = '700 44px -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(letter, size / 2, size / 2 + 2);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function createSoftDotTexture() {
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const grad = ctx.createRadialGradient(size / 2, size / 2, 2, size / 2, size / 2, size * 0.48);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.65, "rgba(255,255,255,0.92)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function buildCurvedArrowArc(colorHex, axisVec, meta) {
  const group = new THREE.Group();
  const radius = 0.0115;
  const pts = [];
  const startA = -Math.PI * 0.72;
  const endA = Math.PI * 0.62;
  for (let i = 0; i <= 18; i += 1) {
    const a = startA + (i / 18) * (endA - startA);
    pts.push(new THREE.Vector3(Math.cos(a) * radius, Math.sin(a) * radius, 0));
  }
  const curve = new THREE.CatmullRomCurve3(pts);
  const visualMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.78,
  });
  const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 18, 0.001, 6, false), visualMat);
  group.add(tube);

  const hitMesh = new THREE.Mesh(
    new THREE.TorusGeometry(radius, 0.0055, 8, 20),
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.0, depthWrite: false }),
  );
  hitMesh.userData = {
    kind: "rotate",
    axisIndex: meta.index,
    axisLabel: meta.index === 2 ? "Wrist Roll" : "Wrist Pitch",
    rotateTarget: meta.index === 2 ? "roll" : "pitch",
    visualGroup: group,
    visualMat,
  };
  group.add(hitMesh);

  const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), axisVec);
  group.quaternion.copy(quat);
  group.position.copy(axisVec).multiplyScalar(0.044);
  return { group, hitMesh };
}

export class PendantStage3D {
  constructor({
    canvas,
    onGizmoDragStart = null,
    onGizmoDrag = null,
    onGizmoRotate = null,
    onGizmoDragEnd = null,
    onGizmoHover = null,
    onBoardPick = null,
  }) {
    this.canvas = canvas;
    this.onGizmoDragStart = onGizmoDragStart;
    this.onGizmoDrag = onGizmoDrag;
    this.onGizmoRotate = onGizmoRotate;
    this.onGizmoDragEnd = onGizmoDragEnd;
    this.onGizmoHover = onGizmoHover;
    this.onBoardPick = onBoardPick;

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(STUDIO_BG);
    this.scene.fog = new THREE.Fog(STUDIO_BG, 2.2, 5.2);

    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 20);
    this.camera.up.set(0, 0, 1);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = true;
    this.controls.minDistance = 0.2;
    this.controls.maxDistance = 2.4;
    this.controls.maxPolarAngle = Math.PI * 0.495;

    // Clean balanced studio 3-point lighting
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xdce2e0, 1.75));
    const key = new THREE.DirectionalLight(0xffffff, 2.05);
    key.position.set(0.65, 1.25, 2.25);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 0.3;
    key.shadow.camera.far = 4.5;
    key.shadow.camera.left = -0.85;
    key.shadow.camera.right = 0.85;
    key.shadow.camera.top = 0.85;
    key.shadow.camera.bottom = -0.85;
    key.shadow.bias = -0.0005;
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xdcebff, 1.05);
    rim.position.set(-1.1, 0.1, 1.35);
    this.scene.add(rim);

    const fill = new THREE.DirectionalLight(0xfff5ec, 0.65);
    fill.position.set(0.9, -0.8, 0.9);
    this.scene.add(fill);

    this.worldRoot = new THREE.Group();
    this.scene.add(this.worldRoot);

    this.bootstrap = null;
    this.manifest = null;
    this.workcellGroup = null;
    this.boardPickMeshes = [];
    this.activeRig = null;
    this.ghostRig = null;
    this.ghostVisibleRequested = false;
    this.ghostOpacityTarget = 0;
    this.ghostOpacityCurrent = 0;
    this.ghostColorTarget = new THREE.Color(0x64748b);
    this.ghostColorCurrent = new THREE.Color(0x64748b);
    this.ghostMaterials = [];
    this.activeMeshEntries = [];
    this.appearanceMode = "studio_graphite";
    this.planValid = true;

    this.gizmoGroup = null;
    this.gizmoArmedRing = null;
    this.gizmoLiveArmed = false;
    this.gizmoLiveDragging = false;
    this.gizmoFrame = "world"; // "world" | "tool"
    this.gizmoHandles = [];
    this.gizmoRotateHandles = [];
    this.gizmoVisible = true;
    this.planeMode = "board";
    this.precision = false;
    this.hoveredHandle = null;
    this.dragState = null;
    this.pointerDownClient = null;

    this.trajectoryLine = null;
    this.visionPieceGroup = new THREE.Group();
    this.worldRoot.add(this.visionPieceGroup);
    this.trajectoryDots = null;
    this.targetBeacon = null;

    this.clearanceHalo = null;
    this.clearanceHaloOpacityTarget = 0;
    this.clearanceHaloOpacityCurrent = 0;
    this.nearLimitBodies = new Set();
    this.tableZ = 0.785;

    this.domeGroup = null;
    this.domeShellGeo = null;
    this.domePointsGeo = null;
    this.domeSampleDirs = [];
    this.domePointDirs = [];
    this.poseDirs = [];
    this.capturedMask = [];
    this.capturedBlend = [];
    this.activePoseIndex = 0;
    this.domeVisible = false;

    this.cameraPreset = "hero";
    this.cameraAnim = null;
    this.cameraPresets = {};

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this._bindPointerEvents();

    this.renderWidth = 0;
    this.renderHeight = 0;
    this.lastTime = performance.now();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas.parentElement || canvas);

    this.animate = this.animate.bind(this);
    this.rafId = requestAnimationFrame(this.animate);
  }

  _bindPointerEvents() {
    this.canvas.addEventListener("wheel", event => {
      if (!this.gizmoVisible || event.ctrlKey) return;
      if (!this.dragState && !this._pickGizmoHandle(event)) return;
      event.stopImmediatePropagation();
      event.preventDefault();
      if (this.gizmoLiveArmed && !this.dragState) return;
      const units = event.deltaMode === 0 ? 1 : 16;
      this.onGizmoDrag?.({deltaWorldM: [0, 0, THREE.MathUtils.clamp(-event.deltaY*units*.00012, -.012, .012)]});
    }, {capture: true, passive: false});
    this.canvas.addEventListener("pointermove", (event) => {
      if (this.dragState) {
        this._handleGizmoDragMove(event);
        return;
      }
      if (!this.gizmoVisible || (!this.gizmoHandles.length && !this.gizmoRotateHandles.length)) {
        return;
      }
      const hit = this._pickGizmoHandle(event);
      if (hit !== this.hoveredHandle) {
        this.hoveredHandle = hit;
        if (!hit) this.canvas.style.cursor = "";
        else this.canvas.style.cursor = hit.userData.kind === "rotate" ? "ew-resize" : "grab";
        this.onGizmoHover?.(hit ? hit.userData.axisLabel : null);
      }
    });

    this.canvas.addEventListener("pointerdown", (event) => {
      if (this.dragState || !event.isPrimary || event.button !== 0 || event.altKey) return;
      this.pointerDownClient = [event.clientX, event.clientY];
      this.cameraAnim = null;
      if (!this.gizmoVisible || (!this.gizmoHandles.length && !this.gizmoRotateHandles.length)) {
        return;
      }
      const hit = this._pickGizmoHandle(event);
      if (!hit) return;
      event.stopImmediatePropagation();
      this.pointerDownClient = null;
      this.controls.enabled = false;
      this.canvas.style.cursor = hit.userData.kind === "rotate" ? "ew-resize" : "grabbing";
      this.canvas.setPointerCapture(event.pointerId);

      if (hit.userData.kind === "free") {
        const origin = this.gizmoGroup.getWorldPosition(new THREE.Vector3());
        const normal = this.planeMode === "screen"
          ? this.camera.getWorldDirection(new THREE.Vector3()) : new THREE.Vector3(0, 0, 1);
        const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, origin);
        this.dragState = {
          kind: "free", pointerId: event.pointerId, plane,
          height: this.planeMode === "height" || event.shiftKey, lastY: event.clientY,
          lastPoint: this.raycaster.ray.intersectPlane(plane, new THREE.Vector3()),
        };
        this.onGizmoDragStart?.({ kind: "free" });
        return;
      }

      if (hit.userData.kind === "rotate") {
        this.dragState = {
          kind: "rotate",
          pointerId: event.pointerId,
          rotateTarget: hit.userData.rotateTarget,
          axisLabel: hit.userData.axisLabel,
          lastX: event.clientX,
          lastY: event.clientY,
        };
        this.onGizmoDragStart?.({
          kind: "rotate",
          rotateTarget: hit.userData.rotateTarget,
          axisLabel: hit.userData.axisLabel,
        });
        return;
      }

      const origin = new THREE.Vector3();
      const axisEnd = new THREE.Vector3();
      this.gizmoGroup.getWorldPosition(origin);
      const axisWorld = hit.userData.axisDir
        .clone()
        .applyQuaternion(this.gizmoGroup.getWorldQuaternion(new THREE.Quaternion()))
        .normalize();
      axisEnd.copy(origin).addScaledVector(axisWorld, 0.08);

      const p0 = origin.clone().project(this.camera);
      const p1 = axisEnd.clone().project(this.camera);
      const rect = this.canvas.getBoundingClientRect();
      const sx = (p1.x - p0.x) * 0.5 * rect.width;
      const sy = -(p1.y - p0.y) * 0.5 * rect.height;
      const pxLen = Math.max(12, Math.hypot(sx, sy));

      this.dragState = {
        kind: "translate",
        pointerId: event.pointerId,
        axisIndex: hit.userData.axisIndex,
        axisLabel: hit.userData.axisLabel,
        axisWorld,
        lastX: event.clientX,
        lastY: event.clientY,
        screenDirX: sx / pxLen,
        screenDirY: sy / pxLen,
        metersPerPx: 0.08 / pxLen,
      };
      this.onGizmoDragStart?.({
        kind: "translate",
        axisIndex: hit.userData.axisIndex,
        axisLabel: hit.userData.axisLabel,
      });
    }, true);

    const endDrag = (event) => {
      if (this.dragState && event.pointerId === this.dragState.pointerId) {
        const finished = this.dragState;
        this.dragState = null;
        this.controls.enabled = true;
        this.canvas.style.cursor = this.hoveredHandle
          ? this.hoveredHandle.userData.kind === "rotate"
            ? "ew-resize"
            : "grab"
          : "";
        if (this.canvas.hasPointerCapture(event.pointerId)) {
          this.canvas.releasePointerCapture(event.pointerId);
        }
        this.onGizmoDragEnd?.({
          kind: finished.kind,
          reason: event.type || "pointerup",
        });
        return;
      }
      // Short click on chessboard/tabletop sets target XY above clicked spot
      if (this.pointerDownClient && event.type === "pointerup" && this.onBoardPick) {
        const moveDist = Math.hypot(
          event.clientX - this.pointerDownClient[0],
          event.clientY - this.pointerDownClient[1],
        );
        this.pointerDownClient = null;
        if (moveDist <= 5 && this.boardPickMeshes.length) {
          const rect = this.canvas.getBoundingClientRect();
          if (rect.width && rect.height) {
            this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
            this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
            this.raycaster.setFromCamera(this.pointer, this.camera);
            const hits = this.raycaster.intersectObjects(this.boardPickMeshes, false);
            if (hits.length) {
              const pt = hits[0].point;
              this.onBoardPick({
                worldPointM: [pt.x, pt.y, pt.z],
                bodyName: hits[0].object.userData.bodyName || "",
              });
            }
          }
        }
      }
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);
    this.canvas.addEventListener("lostpointercapture", endDrag);
  }

  cancelActiveDrag(reason = "cancelled") {
    if (!this.dragState) return false;
    const finished = this.dragState;
    this.dragState = null;
    this.controls.enabled = true;
    this.canvas.style.cursor = "";
    if (
      finished.pointerId !== undefined
      && this.canvas.hasPointerCapture(finished.pointerId)
    ) {
      try {
        this.canvas.releasePointerCapture(finished.pointerId);
      } catch {
        // Ignore already-released pointer capture
      }
    }
    this.onGizmoDragEnd?.({
      kind: finished.kind,
      reason,
    });
    return true;
  }

  setGizmoLiveArmed(armed, dragging = false) {
    this.gizmoLiveArmed = Boolean(armed);
    this.gizmoLiveDragging = Boolean(armed && dragging);
    if (this.gizmoArmedRing) {
      this.gizmoArmedRing.visible = this.gizmoLiveArmed;
      this.gizmoArmedRing.material.color.setHex(this.gizmoLiveDragging ? 0xdc2626 : 0xe65120);
      this.gizmoArmedRing.material.opacity = this.gizmoLiveDragging ? 0.92 : 0.55;
    }
  }

  _pickGizmoHandle(event) {
    if (!this._pointRay(event)) return null;
    const handles = this.precision ? this.gizmoHandles : this.gizmoHandles.slice(0, 1);
    const tipHits = this.raycaster.intersectObjects(handles, false);
    if (tipHits.length) return tipHits[0].object;
    const jaws = this.activeMeshEntries.filter(e => /gripper|moving_jaw/.test(e.bodyName));
    if (this.raycaster.intersectObjects(jaws.map(e => e.mesh), false).length) return handles[0];
    if (!this.precision) return null;
    const rotHits = this.raycaster.intersectObjects(this.gizmoRotateHandles, false);
    return rotHits.length ? rotHits[0].object : null;
  }

  _pointRay(event) {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return false;
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return true;
  }

  _handleGizmoDragMove(event) {
    const ds = this.dragState;
    if (event.pointerId !== ds.pointerId) return;
    if (ds.kind === "free") {
      if (ds.height) {
        const dz = (ds.lastY - event.clientY) * .00065;
        ds.lastY = event.clientY;
        this.onGizmoDrag?.({deltaWorldM:[0, 0, dz]});
        return;
      }
      if (!this._pointRay(event)) return;
      const point = this.raycaster.ray.intersectPlane(ds.plane, new THREE.Vector3());
      if (!point) return;
      const delta = ds.lastPoint && point.clone().sub(ds.lastPoint);
      ds.lastPoint = point;
      if (delta) this.onGizmoDrag?.({ deltaWorldM: delta.toArray() });
      return;
    }
    const dx = event.clientX - ds.lastX;
    const dy = event.clientY - ds.lastY;
    ds.lastX = event.clientX;
    ds.lastY = event.clientY;
    if (ds.kind === "rotate") {
      const deltaRad = (dx - dy * 0.45) * 0.011;
      if (Math.abs(deltaRad) < 1e-4) return;
      this.onGizmoRotate?.({
        rotateTarget: ds.rotateTarget,
        deltaRad,
      });
      return;
    }
    const projPx = dx * ds.screenDirX + dy * ds.screenDirY;
    const deltaM = projPx * ds.metersPerPx;
    if (Math.abs(deltaM) < 1e-4) return;
    const worldDelta = ds.axisWorld.clone().multiplyScalar(deltaM);
    this.onGizmoDrag?.({
      axisIndex: ds.axisIndex,
      deltaWorldM: [worldDelta.x, worldDelta.y, worldDelta.z],
    });
  }

  async load(bootstrap) {
    this.bootstrap = bootstrap;
    const response = await fetch(bootstrap.scene_url, { cache: "no-store" });
    if (!response.ok) throw new Error("Unable to load canonical SO-101 scene manifest.");
    const manifest = await response.json();
    this.manifest = manifest;

    const tableZ = Number(bootstrap.workcell?.table_top_z_m ?? bootstrap.calibration_dome?.table_z_m ?? 0.785);
    this.tableZ = tableZ;

    this._buildStudioFloor(bootstrap);
    this._buildClearanceHalo(bootstrap);

    const stlCache = new Map();
    const stlLoader = new STLLoader();
    const loadStl = (mesh) => {
      if (!stlCache.has(mesh.id)) {
        stlCache.set(
          mesh.id,
          stlLoader.loadAsync(mesh.asset_url).then((geometry) => {
            geometry.scale(...mesh.scale);
            geometry.translate(
              -mesh.compiler_position[0],
              -mesh.compiler_position[1],
              -mesh.compiler_position[2],
            );
            geometry.applyQuaternion(WXYZ(mesh.compiler_quaternion_wxyz).conjugate());
            geometry.computeVertexNormals();
            return geometry;
          }),
        );
      }
      return stlCache.get(mesh.id);
    };

    await this._buildRealWorkcell(manifest, bootstrap.arm_bodies, loadStl);
    this._buildReachRing(bootstrap);

    const geometriesByBody = await this._loadArmBodyGeometries(manifest, bootstrap.arm_bodies, loadStl);

    this.activeRig = this._buildArticulatedRig(bootstrap.kinematic_tree, geometriesByBody, false);
    this.ghostRig = this._buildArticulatedRig(bootstrap.kinematic_tree, geometriesByBody, true);
    this.worldRoot.add(this.ghostRig.root);
    this.worldRoot.add(this.activeRig.root);

    this._buildTcpGizmo();
    this.worldRoot.add(this.gizmoGroup);
    this._buildTrajectoryVisuals();

    this._buildCalibrationDome(bootstrap.calibration_dome, bootstrap.calibration_poses || []);
    this.setDomeVisible(false);

    this._computeCameraPresets(bootstrap);
    this.setCameraPreset("hero", false);

    this.setActiveJoints(bootstrap.home.joints_rad);
    this.setGhostJoints(bootstrap.home.joints_rad, false);
    this.resize();
  }

  _buildStudioFloor(bootstrap) {
    const center = bootstrap.workcell?.board_center_m || bootstrap.calibration_dome?.center_m || [0, 0.5, 0.785];
    const gridTex = createStudioGridTexture();
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(3.4, 3.4),
      new THREE.MeshBasicMaterial({ map: gridTex }),
    );
    floor.position.set(center[0], center[1], this.tableZ - 0.042);
    this.worldRoot.add(floor);
  }

  async _buildRealWorkcell(manifest, armBodyNames, loadStl) {
    const armSet = new Set(armBodyNames);
    const meshesById = new Map(manifest.meshes.map((m) => [m.id, m]));
    const bodyGroups = new Map();
    const root = new THREE.Group();
    root.name = "canonical_workcell";
    this.boardPickMeshes = [];

    for (const body of manifest.bodies) {
      if (armSet.has(body.name) || IGNORED_WORKCELL_BODIES.has(body.name)) continue;
      const grp = new THREE.Group();
      grp.name = body.name;
      grp.position.fromArray(body.initial_position);
      grp.quaternion.copy(WXYZ(body.initial_quaternion_wxyz));
      bodyGroups.set(body.name, grp);
      root.add(grp);
    }

    for (const geom of manifest.geoms) {
      const bodyName = manifest.bodies[geom.body_id]?.name;
      if (!bodyName || !bodyGroups.has(bodyName)) continue;
      if (geom.rgba && geom.rgba[3] < 0.08) continue;

      let geometry = null;
      if (geom.type === "mesh") {
        const meshDef = meshesById.get(geom.mesh_id);
        if (!meshDef) continue;
        geometry = (await loadStl(meshDef)).clone();
      } else {
        geometry = primitiveGeometry(geom);
      }
      if (!geometry) continue;

      const isRightArm = bodyName.startsWith("right_");
      const isTable = bodyName === "measured_table";
      const isBoard = bodyName === "chess_board";
      const [r, g, b, a] = geom.rgba || [0.65, 0.65, 0.65, 1];

      let material;
      if (isRightArm) {
        // Keep the parked opposite arm quiet and architectural
        material = new THREE.MeshStandardMaterial({
          color: 0xcbd2d9,
          roughness: 0.62,
          metalness: 0.08,
          transparent: true,
          opacity: 0.62,
        });
      } else if (isTable) {
        const c = new THREE.Color(r, g, b).lerp(new THREE.Color(0xeaece9), 0.42);
        material = new THREE.MeshStandardMaterial({
          color: c,
          roughness: 0.85,
          metalness: 0.02,
        });
      } else {
        material = new THREE.MeshStandardMaterial({
          color: new THREE.Color(r, g, b),
          roughness: isBoard ? 0.62 : 0.56,
          metalness: geom.type === "mesh" ? 0.08 : 0.03,
          transparent: a < 0.99,
          opacity: a,
        });
      }

      const mesh = new THREE.Mesh(geometry, material);
      mesh.name = geom.name || bodyName;
      mesh.position.fromArray(geom.position);
      mesh.quaternion.copy(WXYZ(geom.quaternion_wxyz));
      mesh.castShadow = !isTable && !isRightArm;
      mesh.receiveShadow = isTable || isBoard || bodyName === "fiducial_sheet";
      mesh.userData.bodyName = bodyName;
      bodyGroups.get(bodyName).add(mesh);

      if (isBoard || isTable) {
        this.boardPickMeshes.push(mesh);
      }
    }

    this.workcellGroup = root;
    this.worldRoot.add(root);
  }

  _buildReachRing(bootstrap) {
    const base = bootstrap.workcell?.base_xyz_m;
    const radius = Number(bootstrap.workcell?.max_reach_m) || 0.44;
    if (!base) return;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(radius - 0.0025, radius, 96),
      new THREE.MeshBasicMaterial({
        color: 0x64748b,
        transparent: true,
        opacity: 0.24,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    );
    ring.position.set(base[0], base[1], this.tableZ + 0.0018);
    ring.renderOrder = 2;
    this.worldRoot.add(ring);
  }

  _buildClearanceHalo(bootstrap) {
    const center = bootstrap.workcell?.board_center_m || bootstrap.calibration_dome?.center_m || [0, 0.5, 0.785];
    const ringGeo = new THREE.RingGeometry(0.022, 0.044, 40);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xe65120,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.set(center[0], center[1], this.tableZ + 0.0024);
    ring.renderOrder = 5;
    ring.visible = false;
    this.clearanceHalo = ring;
    this.worldRoot.add(ring);
  }

  _buildTrajectoryVisuals() {
    const lineGeo = new THREE.BufferGeometry();
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x2563eb,
      transparent: true,
      opacity: 0.85,
      depthTest: false,
    });
    this.trajectoryLine = new THREE.Line(lineGeo, lineMat);
    this.trajectoryLine.renderOrder = 7;
    this.trajectoryLine.visible = false;
    this.worldRoot.add(this.trajectoryLine);

    const dotsGeo = new THREE.BufferGeometry();
    const dotsMat = new THREE.PointsMaterial({
      color: 0x2563eb,
      size: 0.0075,
      map: createSoftDotTexture(),
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      depthTest: false,
      sizeAttenuation: true,
    });
    this.trajectoryDots = new THREE.Points(dotsGeo, dotsMat);
    this.trajectoryDots.renderOrder = 8;
    this.trajectoryDots.visible = false;
    this.worldRoot.add(this.trajectoryDots);

    // Subtle target ring at the ghost TCP
    const beaconGeo = new THREE.RingGeometry(0.009, 0.013, 32);
    const beaconMat = new THREE.MeshBasicMaterial({
      color: 0x2563eb,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthTest: false,
    });
    this.targetBeacon = new THREE.Mesh(beaconGeo, beaconMat);
    this.targetBeacon.renderOrder = 9;
    this.targetBeacon.visible = false;
    this.worldRoot.add(this.targetBeacon);

    // WorldForge predicted physical TCP path (distinct warm-teal overlay)
    const predGeo = new THREE.BufferGeometry();
    const predMat = new THREE.LineBasicMaterial({
      color: 0x0f766e,
      transparent: true,
      opacity: 0.92,
      depthTest: false,
    });
    this.predictedTrajectoryLine = new THREE.Line(predGeo, predMat);
    this.predictedTrajectoryLine.renderOrder = 8;
    this.predictedTrajectoryLine.visible = false;
    this.worldRoot.add(this.predictedTrajectoryLine);
  }

  setPlannedTrajectory(pointsM, isValid = true, predictedPointsM = null) {
    this.planValid = Boolean(isValid);
    const colorHex = this.planValid ? 0x2563eb : 0xe65120;
    if (!Array.isArray(pointsM) || pointsM.length < 2) {
      if (this.trajectoryLine) this.trajectoryLine.visible = false;
      if (this.trajectoryDots) this.trajectoryDots.visible = false;
      if (this.targetBeacon) this.targetBeacon.visible = false;
      if (this.predictedTrajectoryLine) this.predictedTrajectoryLine.visible = false;
      return;
    }
    const flat = new Float32Array(pointsM.length * 3);
    for (let i = 0; i < pointsM.length; i += 1) {
      flat[i * 3] = Number(pointsM[i][0]) || 0;
      flat[i * 3 + 1] = Number(pointsM[i][1]) || 0;
      flat[i * 3 + 2] = Number(pointsM[i][2]) || 0;
    }
    this.trajectoryLine.geometry.dispose();
    this.trajectoryLine.geometry = new THREE.BufferGeometry();
    this.trajectoryLine.geometry.setAttribute("position", new THREE.BufferAttribute(flat, 3));
    this.trajectoryLine.material.color.setHex(colorHex);
    this.trajectoryLine.visible = true;

    this.trajectoryDots.geometry.dispose();
    this.trajectoryDots.geometry = new THREE.BufferGeometry();
    this.trajectoryDots.geometry.setAttribute("position", new THREE.BufferAttribute(flat, 3));
    this.trajectoryDots.material.color.setHex(colorHex);
    this.trajectoryDots.visible = true;

    const last = pointsM[pointsM.length - 1];
    this.targetBeacon.position.set(last[0], last[1], last[2]);
    this.targetBeacon.material.color.setHex(colorHex);
    this.targetBeacon.visible = true;

    if (this.predictedTrajectoryLine) {
      if (Array.isArray(predictedPointsM) && predictedPointsM.length >= 2) {
        const pFlat = new Float32Array(predictedPointsM.length * 3);
        for (let i = 0; i < predictedPointsM.length; i += 1) {
          pFlat[i * 3] = Number(predictedPointsM[i][0]) || 0;
          pFlat[i * 3 + 1] = Number(predictedPointsM[i][1]) || 0;
          pFlat[i * 3 + 2] = Number(predictedPointsM[i][2]) || 0;
        }
        this.predictedTrajectoryLine.geometry.dispose();
        this.predictedTrajectoryLine.geometry = new THREE.BufferGeometry();
        this.predictedTrajectoryLine.geometry.setAttribute("position", new THREE.BufferAttribute(pFlat, 3));
        this.predictedTrajectoryLine.visible = true;
      } else {
        this.predictedTrajectoryLine.visible = false;
      }
    }
  }

  setSafetyFeedback({
    clearanceMm = 100,
    nearLimitBodyNames = [],
    alignmentRatio = 0,
    planValid = true,
  } = {}) {
    this.planValid = Boolean(planValid);
    if (this.clearanceHalo && this.activeRig?.tcpGroup) {
      const tcp = this.getActiveTcpWorldPosition();
      this.clearanceHalo.position.set(tcp[0], tcp[1], this.tableZ + 0.0024);
      const proximity = Math.max(0, Math.min(1, (28 - clearanceMm) / 22));
      this.clearanceHaloOpacityTarget = proximity * 0.62;
    }

    this.nearLimitBodies = new Set(nearLimitBodyNames);
    for (const item of this.activeMeshEntries) {
      const mat = item.mesh.material;
      if (!mat?.emissive) continue;
      if (this.nearLimitBodies.has(item.bodyName)) {
        mat.emissive.setHex(0xe65120);
        mat.emissiveIntensity = 0.28;
      } else {
        mat.emissive.setHex(0x000000);
        mat.emissiveIntensity = 0;
      }
    }

    if (!this.planValid) {
      this.ghostColorTarget.setHex(0xe65120);
    } else {
      const t = Math.max(0, Math.min(1, Number(alignmentRatio) || 0));
      this.ghostColorTarget.setHex(0x64748b).lerp(new THREE.Color(0x22c55e), t);
    }
  }

  async _loadArmBodyGeometries(manifest, armBodyNames, loadStl) {
    const allowed = new Set(armBodyNames);
    const bodyIdToName = new Map(manifest.bodies.map((b, idx) => [idx, b.name]));
    const meshesById = new Map(manifest.meshes.map((m) => [m.id, m]));

    const byBody = new Map();
    for (const name of armBodyNames) byBody.set(name, []);

    for (const geom of manifest.geoms) {
      const bodyName = bodyIdToName.get(geom.body_id);
      if (!bodyName || !allowed.has(bodyName)) continue;
      if (geom.rgba && geom.rgba[3] < 0.08) continue;
      let geometry = null;
      if (geom.type === "mesh") {
        const meshDef = meshesById.get(geom.mesh_id);
        if (!meshDef) continue;
        geometry = (await loadStl(meshDef)).clone();
      } else {
        geometry = primitiveGeometry(geom);
      }
      if (!geometry) continue;
      byBody.get(bodyName).push({
        name: geom.name || "",
        geometry,
        position: geom.position,
        quatWxyz: geom.quaternion_wxyz,
        originalRgba: geom.rgba || [0.3, 0.3, 0.3, 1],
      });
    }
    return byBody;
  }

  _studioMaterialForGeom(bodyName, geomEntry) {
    const isAccent =
      /horn|ring|motor|camera|clamp|jaw/i.test(geomEntry.name)
      || bodyName === "left_edge_clamp";
    if (isAccent) {
      return new THREE.MeshStandardMaterial({
        color: 0x3b424c,
        roughness: 0.32,
        metalness: 0.45,
      });
    }
    return new THREE.MeshStandardMaterial({
      color: 0x24282e,
      roughness: 0.38,
      metalness: 0.28,
    });
  }

  _originalMaterialForGeom(geomEntry) {
    const [r, g, b, a] = geomEntry.originalRgba;
    return new THREE.MeshStandardMaterial({
      color: new THREE.Color(r, g, b),
      roughness: 0.52,
      metalness: 0.12,
      transparent: a < 0.99,
      opacity: a,
    });
  }

  _buildArticulatedRig(kinematicTree, geometriesByBody, isGhost) {
    const root = new THREE.Group();
    const groupsByName = new Map();
    const jointBindings = [];

    for (const node of kinematicTree.nodes) {
      const group = new THREE.Group();
      group.name = `${isGhost ? "ghost_" : ""}${node.name}`;
      group.position.fromArray(node.pos);
      const baseQuat = WXYZ(node.quat_wxyz);
      group.quaternion.copy(baseQuat);
      groupsByName.set(node.name, group);

      if (node.joint_index !== null && node.joint_index !== undefined) {
        jointBindings.push({
          jointIndex: node.joint_index,
          group,
          baseQuat: baseQuat.clone(),
          axis: new THREE.Vector3().fromArray(node.joint_axis).normalize(),
        });
      }

      const entries = geometriesByBody.get(node.name) || [];
      for (const entry of entries) {
        let material;
        if (isGhost) {
          material = new THREE.MeshStandardMaterial({
            color: 0x64748b,
            roughness: 0.52,
            metalness: 0.08,
            transparent: true,
            opacity: 0.0,
            depthWrite: false,
          });
          this.ghostMaterials.push(material);
        } else {
          material = this._studioMaterialForGeom(node.name, entry);
        }
        const mesh = new THREE.Mesh(entry.geometry.clone(), material);
        mesh.position.fromArray(entry.position);
        mesh.quaternion.copy(WXYZ(entry.quatWxyz));
        mesh.castShadow = !isGhost;
        mesh.receiveShadow = !isGhost;
        if (isGhost) mesh.renderOrder = 3;
        group.add(mesh);

        if (!isGhost) {
          this.activeMeshEntries.push({ mesh, bodyName: node.name, entry });
        }
      }
    }

    for (const node of kinematicTree.nodes) {
      const group = groupsByName.get(node.name);
      const parentGroup = node.parent !== "world" ? groupsByName.get(node.parent) : null;
      if (parentGroup) parentGroup.add(group);
      else root.add(group);
    }

    const tcpSite = kinematicTree.tcp_site;
    const tcpGroup = new THREE.Group();
    tcpGroup.name = `${isGhost ? "ghost_" : ""}tcp_frame`;
    tcpGroup.position.fromArray(tcpSite.pos);
    tcpGroup.quaternion.copy(WXYZ(tcpSite.quat_wxyz));
    groupsByName.get(tcpSite.parent)?.add(tcpGroup);

    return { root, groupsByName, jointBindings, tcpGroup };
  }

  _applyJointsToRig(rig, jointsRad) {
    if (!rig || !jointsRad) return;
    const rot = new THREE.Quaternion();
    for (const binding of rig.jointBindings) {
      const angle = Number(jointsRad[binding.jointIndex]) || 0;
      rot.setFromAxisAngle(binding.axis, angle);
      binding.group.quaternion.copy(binding.baseQuat).multiply(rot);
    }
    rig.root.updateMatrixWorld(true);
  }

  _syncGizmoPose() {
    if (!this.gizmoGroup) return;
    // Anchor the 3D drag gizmo to the GHOST TCP whenever a target is planned,
    // so dragging moves the handle 1:1 with the ghost arm!
    const anchorRig =
      this.ghostVisibleRequested && this.ghostRig?.tcpGroup
        ? this.ghostRig
        : this.activeRig;
    if (!anchorRig?.tcpGroup) return;
    anchorRig.root.updateMatrixWorld(true);
    const pos = new THREE.Vector3();
    anchorRig.tcpGroup.getWorldPosition(pos);
    this.gizmoGroup.position.copy(pos);
    if (this.gizmoFrame === "tool") {
      const quat = new THREE.Quaternion();
      anchorRig.tcpGroup.getWorldQuaternion(quat);
      this.gizmoGroup.quaternion.copy(quat);
    } else {
      this.gizmoGroup.quaternion.identity();
    }
  }

  setGizmoFrame(frame) {
    this.gizmoFrame = frame === "tool" ? "tool" : "world";
    this._syncGizmoPose();
  }

  setActiveJoints(jointsRad) {
    this._applyJointsToRig(this.activeRig, jointsRad);
    this._syncGizmoPose();
  }

  setGhostJoints(jointsRad, visible = true) {
    this.ghostVisibleRequested = Boolean(visible);
    this._applyJointsToRig(this.ghostRig, jointsRad);
    this.ghostOpacityTarget = visible ? (this.planValid ? 0.30 : 0.42) : 0.0;
    if (this.ghostRig) {
      this.ghostRig.root.visible = visible || this.ghostOpacityCurrent > 0.01;
    }
    this._syncGizmoPose();
  }

  setAppearanceMode(mode) {
    this.appearanceMode = mode === "workcell_original" ? "workcell_original" : "studio_graphite";
    for (const item of this.activeMeshEntries) {
      item.mesh.material?.dispose?.();
      item.mesh.material =
        this.appearanceMode === "workcell_original"
          ? this._originalMaterialForGeom(item.entry)
          : this._studioMaterialForGeom(item.bodyName, item.entry);
    }
  }

  setGizmoVisible(visible) {
    this.gizmoVisible = Boolean(visible);
    if (this.gizmoGroup) this.gizmoGroup.visible = this.gizmoVisible;
  }

  setDomeVisible(visible) {
    this.domeVisible = Boolean(visible);
    if (this.domeGroup) this.domeGroup.visible = this.domeVisible;
  }

  getActiveTcpWorldPosition() {
    if (!this.activeRig?.tcpGroup) return [0, 0, 0];
    this.activeRig.root.updateMatrixWorld(true);
    const v = new THREE.Vector3();
    this.activeRig.tcpGroup.getWorldPosition(v);
    return [v.x, v.y, v.z];
  }

  getGhostTcpWorldPosition() {
    if (!this.ghostRig?.tcpGroup) return this.getActiveTcpWorldPosition();
    this.ghostRig.root.updateMatrixWorld(true);
    const v = new THREE.Vector3();
    this.ghostRig.tcpGroup.getWorldPosition(v);
    return [v.x, v.y, v.z];
  }

  _buildTcpGizmo() {
    const group = new THREE.Group();
    const axisLen = 0.068;
    this.gizmoHandles = [];
    this.gizmoRotateHandles = [];

    const freeHandle = new THREE.Sprite(new THREE.SpriteMaterial({
      map: createAxisBadgeTexture("✥", "#ed541a"), depthTest: false,
    }));
    freeHandle.scale.set(0.033, 0.033, 1);
    freeHandle.renderOrder = 11;
    freeHandle.userData = { kind: "free", axisLabel: "in any screen direction" };
    group.add(freeHandle);
    this.gizmoHandles.push(freeHandle);

    for (const item of AXIS_META) {
      const shaft = new THREE.Mesh(
        new THREE.CylinderGeometry(0.0012, 0.0012, axisLen, 10),
        new THREE.MeshBasicMaterial({
          color: item.hex,
          transparent: true,
          opacity: 0.82,
          depthTest: false,
        }),
      );
      shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), item.dir);
      shaft.position.copy(item.dir).multiplyScalar(axisLen * 0.5);
      shaft.renderOrder = 9;
      group.add(shaft);

      const arc = buildCurvedArrowArc(item.hex, item.dir, item);
      group.add(arc.group);
      this.gizmoRotateHandles.push(arc.hitMesh);

      const spriteMat = new THREE.SpriteMaterial({
        map: createAxisBadgeTexture(item.label, item.color),
        depthTest: false,
      });
      const sprite = new THREE.Sprite(spriteMat);
      sprite.position.copy(item.dir).multiplyScalar(axisLen + 0.013);
      sprite.scale.set(0.025, 0.025, 1);
      sprite.renderOrder = 10;
      sprite.userData = {
        kind: "translate",
        axisIndex: item.index,
        axisLabel: item.label,
        axisDir: item.dir.clone(),
      };
      group.add(sprite);
      this.gizmoHandles.push(sprite);
    }

    // Subtle visual ring shown ONLY when physical Live Drag is explicitly armed
    const armedRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.022, 0.0022, 10, 32),
      new THREE.MeshBasicMaterial({
        color: 0xe65120,
        transparent: true,
        opacity: 0.55,
        depthTest: false,
      }),
    );
    armedRing.renderOrder = 9;
    armedRing.visible = false;
    group.add(armedRing);
    this.gizmoArmedRing = armedRing;

    this.gizmoGroup = group;
    this.setPrecision(false);
    this.requestMarker = new THREE.Mesh(new THREE.RingGeometry(.005, .008, 36),
      new THREE.MeshBasicMaterial({color: 0xed541a, transparent:true, opacity:.9, depthTest:false}));
    this.requestMarker.renderOrder = 14;
    this.requestMarker.visible = false;
    this.worldRoot.add(this.requestMarker);
  }

  setPrecision(enabled) {
    this.precision = enabled;
    for (const c of this.gizmoGroup.children) {
      if (c !== this.gizmoArmedRing && c !== this.gizmoHandles[0]) c.visible = enabled;
    }
  }

  showRequest(point) {
    if (!this.requestMarker) return;
    this.requestMarker.visible = Boolean(point);
    if (point) this.requestMarker.position.fromArray(point);
  }

  _buildCalibrationDome(dome, poses) {
    const group = new THREE.Group();
    const [cx, cy, cz] = dome.center_m;
    const radius = Number(dome.radius_m) || 0.135;
    const boardSize = Number(dome.board_size_m) || 0.135;
    const [fx, fy] = dome.forward_xy || [0, -1];
    const yaw = Math.atan2(fy, fx) - Math.PI / 2;

    group.position.set(cx, cy, cz);

    const board = new THREE.Mesh(
      new THREE.PlaneGeometry(boardSize, boardSize * 0.76),
      new THREE.MeshBasicMaterial({ map: createCharucoTexture() }),
    );
    board.position.set(0, 0, 0.0016);
    board.rotation.z = yaw;
    group.add(board);

    const shellGeo = new THREE.SphereGeometry(radius, 48, 26, 0, Math.PI * 2, 0, Math.PI * 0.5);
    shellGeo.rotateX(Math.PI / 2);
    const posAttr = shellGeo.attributes.position;
    const colors = new Float32Array(posAttr.count * 4);
    this.domeSampleDirs = [];
    for (let i = 0; i < posAttr.count; i += 1) {
      const vx = posAttr.getX(i);
      const vy = posAttr.getY(i);
      const vz = posAttr.getZ(i);
      const len = Math.max(1e-6, Math.hypot(vx, vy, vz));
      this.domeSampleDirs.push([vx / len, vy / len, vz / len]);
      colors[i * 4] = 0.88;
      colors[i * 4 + 1] = 0.91;
      colors[i * 4 + 2] = 0.92;
      colors[i * 4 + 3] = 0.16;
    }
    shellGeo.setAttribute("color", new THREE.BufferAttribute(colors, 4));
    const shellMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const shell = new THREE.Mesh(shellGeo, shellMat);
    shell.renderOrder = 3;
    group.add(shell);
    this.domeShellGeo = shellGeo;

    const numDots = 240;
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const dotPositions = new Float32Array(numDots * 3);
    const dotColors = new Float32Array(numDots * 3);
    this.domePointDirs = [];
    for (let i = 0; i < numDots; i += 1) {
      const z = 0.1 + ((i + 0.5) / numDots) * 0.89;
      const rxy = Math.sqrt(Math.max(0, 1 - z * z));
      const theta = i * goldenAngle;
      const dx = Math.cos(theta) * rxy;
      const dy = Math.sin(theta) * rxy;
      this.domePointDirs.push([dx, dy, z]);
      dotPositions[i * 3] = dx * (radius + 0.0012);
      dotPositions[i * 3 + 1] = dy * (radius + 0.0012);
      dotPositions[i * 3 + 2] = z * (radius + 0.0012);
      dotColors[i * 3] = 0.68;
      dotColors[i * 3 + 1] = 0.72;
      dotColors[i * 3 + 2] = 0.75;
    }
    const pointsGeo = new THREE.BufferGeometry();
    pointsGeo.setAttribute("position", new THREE.BufferAttribute(dotPositions, 3));
    pointsGeo.setAttribute("color", new THREE.BufferAttribute(dotColors, 3));
    const pointsMat = new THREE.PointsMaterial({
      size: 0.0068,
      map: createSoftDotTexture(),
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
      sizeAttenuation: true,
    });
    const dots = new THREE.Points(pointsGeo, pointsMat);
    dots.renderOrder = 4;
    group.add(dots);
    this.domePointsGeo = pointsGeo;

    this.poseDirs = poses.map((p) => p.dome_direction || [0, 0, 1]);
    this.capturedMask = poses.map(() => false);
    this.capturedBlend = poses.map(() => 0);

    this.domeGroup = group;
    this.worldRoot.add(group);
    this._refreshDomeColors();
  }

  setCalibrationCoverage(capturedMask, activePoseIndex = 0) {
    this.capturedMask = capturedMask.map(Boolean);
    this.activePoseIndex = activePoseIndex;
    if (this.capturedBlend.length !== this.capturedMask.length) {
      this.capturedBlend = this.capturedMask.map((v) => (v ? 1 : 0));
    }
  }

  _refreshDomeColors() {
    if (!this.domeShellGeo || !this.domePointsGeo) return;
    const shellColors = this.domeShellGeo.attributes.color;
    const dotColors = this.domePointsGeo.attributes.color;

    const coverageAt = (dir) => {
      let cov = 0;
      for (let p = 0; p < this.poseDirs.length; p += 1) {
        const w = this.capturedBlend[p] || 0;
        if (w < 0.005) continue;
        const pd = this.poseDirs[p];
        const dot = Math.max(-1, Math.min(1, dir[0] * pd[0] + dir[1] * pd[1] + dir[2] * pd[2]));
        const distSq = Math.max(0, 2 - 2 * dot);
        const kernel = Math.exp(-distSq / 0.52) * w;
        cov = Math.min(1, cov + kernel);
      }
      return cov;
    };

    for (let i = 0; i < this.domeSampleDirs.length; i += 1) {
      const dir = this.domeSampleDirs[i];
      const cov = coverageAt(dir);
      const rimFade = Math.min(1, Math.pow(Math.max(0, dir[2]) / 0.34, 1.35));
      const r = 0.89 * (1 - cov) + 0.24 * cov;
      const g = 0.91 * (1 - cov) + 0.79 * cov;
      const b = 0.92 * (1 - cov) + 0.43 * cov;
      const a = (0.14 * (1 - cov) + 0.56 * cov) * rimFade;
      shellColors.setXYZW(i, r, g, b, a);
    }
    shellColors.needsUpdate = true;

    for (let i = 0; i < this.domePointDirs.length; i += 1) {
      const dir = this.domePointDirs[i];
      const cov = coverageAt(dir);
      const r = 0.66 * (1 - cov) + 0.14 * cov;
      const g = 0.70 * (1 - cov) + 0.64 * cov;
      const b = 0.73 * (1 - cov) + 0.33 * cov;
      dotColors.setXYZ(i, r, g, b);
    }
    dotColors.needsUpdate = true;
  }

  setDetectedPieces(pieces) {
    while (this.visionPieceGroup.children.length > 0) {
      const child = this.visionPieceGroup.children.pop();
      child.geometry?.dispose?.();
      child.material?.dispose?.();
    }
    if (!Array.isArray(pieces) || pieces.length === 0) return;
    for (const p of pieces) {
      const xyz = p?.xyz_grasp_m;
      if (!Array.isArray(xyz) || xyz.length !== 3) continue;
      const ringGeo = new THREE.RingGeometry(0.011, 0.016, 28);
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0x10b981,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.set(Number(xyz[0]), Number(xyz[1]), Number(xyz[2]) - 0.006);
      this.visionPieceGroup.add(ring);
    }
  }

  _computeCameraPresets(bootstrap) {
    const board = bootstrap.workcell?.board_center_m || bootstrap.calibration_dome.center_m;
    const base = bootstrap.workcell?.base_xyz_m || [board[0], board[1] + 0.3, board[2]];
    const [bx, by] = base;
    const [cx, cy, cz] = board;
    const midX = (cx + bx) * 0.5;
    const midY = (cy + by) * 0.5;

    // Pull back cleanly so the whole arm, TCP gizmo, AND chessboard stay in view
    // with generous breathing room around the floating card and bottom dock.
    this.cameraPresets = {
      joints: {
        position: new THREE.Vector3(bx - 0.89, by - 0.25, cz + 0.33),
        target: new THREE.Vector3(bx, by - 0.015, cz + 0.13),
      },
      hero: {
        position: new THREE.Vector3(midX - 0.64, midY - 0.46, cz + 0.54),
        target: new THREE.Vector3(midX + 0.04, midY - 0.02, cz + 0.06),
      },
      overhead: {
        position: new THREE.Vector3(midX - 0.02, midY - 0.08, cz + 0.82),
        target: new THREE.Vector3(cx, cy, cz + 0.01),
      },
      side: {
        position: new THREE.Vector3(midX - 0.74, midY + 0.06, cz + 0.24),
        target: new THREE.Vector3(midX, midY - 0.02, cz + 0.09),
      },
      tcp: {
        position: new THREE.Vector3(cx - 0.26, cy - 0.24, cz + 0.28),
        target: new THREE.Vector3(cx, cy, cz + 0.06),
      },
      dome: {
        position: new THREE.Vector3(
          bootstrap.calibration_dome.center_m[0] - 0.34,
          bootstrap.calibration_dome.center_m[1] - 0.28,
          bootstrap.calibration_dome.center_m[2] + 0.30,
        ),
        target: new THREE.Vector3(
          bootstrap.calibration_dome.center_m[0] + 0.02,
          bootstrap.calibration_dome.center_m[1],
          bootstrap.calibration_dome.center_m[2] + 0.07,
        ),
      },
    };
  }

  frameMeasuredHandle() {
    // Only on initial connection. The folded tool can be behind the toolbar.
    if (this.cameraPreset !== "hero" || this.dragState || this.cameraAnim) return;
    const camera = this.camera;
    const offset = camera.position.clone().sub(this.controls.target);
    for (let i = 0; i < 8; i++) {
      camera.updateMatrixWorld();
      const p = this.gizmoGroup.position.clone().project(camera);
      if (p.y < 0.64 && Math.abs(p.x) < 0.82) break;
      offset.setLength(Math.min(this.controls.maxDistance, offset.length() * 1.1));
      camera.position.copy(this.controls.target).add(offset);
      this.controls.update();
    }
  }

  setCameraPreset(name, animate = true) {
    const preset = this.cameraPresets[name];
    if (!preset) return;
    this.cameraPreset = name;
    this.renderWidth = 0;
    this.resize();
    if (!animate) {
      this.camera.position.copy(preset.position);
      this.controls.target.copy(preset.target);
      this.controls.update();
      this.cameraAnim = null;
      return;
    }
    this.cameraAnim = {
      startPos: this.camera.position.clone(),
      startTarget: this.controls.target.clone(),
      endPos: preset.position.clone(),
      endTarget: preset.target.clone(),
      t: 0,
      duration: 0.48,
    };
  }

  cycleCameraPreset() {
    const order = ["hero", "overhead", "side", "tcp"];
    const next = order[(order.indexOf(this.cameraPreset) + 1) % order.length];
    this.setCameraPreset(next, true);
    return next;
  }

  resize() {
    const parent = this.canvas.parentElement || this.canvas;
    const w = Math.max(1, parent.clientWidth);
    const h = Math.max(1, parent.clientHeight);
    if (this.renderWidth !== w || this.renderHeight !== h) {
      this.renderWidth = w;
      this.renderHeight = h;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      // Compose around the unoccluded stage, keeping the whole board in frame.
      const jointView = this.cameraPreset === "joints";
      const beside = jointView && getComputedStyle(parent).getPropertyValue("--joint-panel-width");
      const narrow = w <= 760;
      let side = narrow ? 0 : Math.min(205, w*.19);
      let center = h * (narrow ? .31 : .43);
      this.camera.zoom = narrow ? .54 : .83;
      if (beside) {
        side = (w - document.querySelector("#guided-card").offsetLeft) / 2;
        center = (h - 76) / 2;
        this.camera.zoom = Math.max(.38, (h - 200) / h * 1.3);
      } else if (jointView && narrow) {
        center = Math.max(94, (h - 397) / 2);
        this.camera.zoom = Math.min(.54, Math.max(.28, (h - 465) / h * 1.18));
      }
      this.camera.setViewOffset(w, h, side, h / 2 - center, w, h);
      this.camera.updateProjectionMatrix();
    }
  }

  animate(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;

    if (this.cameraAnim) {
      this.cameraAnim.t += dt / this.cameraAnim.duration;
      const u = Math.min(1, this.cameraAnim.t);
      const ease = 1 - Math.pow(1 - u, 3);
      this.camera.position.lerpVectors(this.cameraAnim.startPos, this.cameraAnim.endPos, ease);
      this.controls.target.lerpVectors(this.cameraAnim.startTarget, this.cameraAnim.endTarget, ease);
      if (u >= 1) this.cameraAnim = null;
    }

    const gDiff = this.ghostOpacityTarget - this.ghostOpacityCurrent;
    this.ghostColorCurrent.lerp(this.ghostColorTarget, Math.min(1, dt * 8));
    if (Math.abs(gDiff) > 0.002) {
      this.ghostOpacityCurrent += gDiff * Math.min(1, dt * 10);
      if (this.ghostRig) this.ghostRig.root.visible = this.ghostOpacityCurrent > 0.008;
    }
    for (const mat of this.ghostMaterials) {
      mat.opacity = this.ghostOpacityCurrent;
      mat.color.copy(this.ghostColorCurrent);
    }

    if (this.clearanceHalo) {
      const hDiff = this.clearanceHaloOpacityTarget - this.clearanceHaloOpacityCurrent;
      if (Math.abs(hDiff) > 0.002) {
        this.clearanceHaloOpacityCurrent += hDiff * Math.min(1, dt * 10);
      }
      const pulse = this.clearanceHaloOpacityCurrent > 0.05 ? 0.86 + 0.14 * Math.sin(now * 0.008) : 1;
      this.clearanceHalo.material.opacity = this.clearanceHaloOpacityCurrent * pulse;
      this.clearanceHalo.visible = this.clearanceHaloOpacityCurrent > 0.01;
    }

    if (this.requestMarker) this.requestMarker.quaternion.copy(this.camera.quaternion);
    for (const handle of this.gizmoHandles) {
      // Keep the hit area stable in CSS pixels across zoom and phone layouts.
      const distance = this.camera.position.distanceTo(this.gizmoGroup.position);
      const metersPerPixel = 2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2))
        * distance / (this.camera.zoom * this.renderHeight);
      const size = handle.userData.kind === "free" ? 52 * metersPerPixel : 0.025;
      const targetScale = handle === this.hoveredHandle ? size * 1.2 : size;
      const cur = handle.scale.x;
      const next = cur + (targetScale - cur) * Math.min(1, dt * 16);
      handle.scale.set(next, next, 1);
    }
    for (const rHandle of this.gizmoRotateHandles) {
      const active = rHandle === this.hoveredHandle;
      const grp = rHandle.userData.visualGroup;
      if (!grp) continue;
      const targetS = active ? 1.2 : 1.0;
      const nextS = grp.scale.x + (targetS - grp.scale.x) * Math.min(1, dt * 16);
      grp.scale.set(nextS, nextS, nextS);
      if (rHandle.userData.visualMat) {
        rHandle.userData.visualMat.opacity = active ? 1.0 : 0.78;
      }
    }

    let domeDirty = false;
    for (let i = 0; i < this.capturedMask.length; i += 1) {
      const target = this.capturedMask[i] ? 1 : 0;
      const cur = this.capturedBlend[i] || 0;
      const diff = target - cur;
      if (Math.abs(diff) > 0.003) {
        this.capturedBlend[i] = cur + diff * Math.min(1, dt * 4.2);
        domeDirty = true;
      } else if (cur !== target) {
        this.capturedBlend[i] = target;
        domeDirty = true;
      }
    }
    if (domeDirty) this._refreshDomeColors();

    this.controls.update();
    this.resize();
    this.renderer.render(this.scene, this.camera);
    this.rafId = requestAnimationFrame(this.animate);
  }
}
