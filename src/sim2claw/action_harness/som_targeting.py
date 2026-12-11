"""Robot-independent Set-of-Mark (SoM) semantic object & destination selection.

Separates semantic intent from metric grounding:
  1. Upstream segmentation/detectors produce candidate objects and optional
     destination slots with calibrated 2D/3D anchors (``SoMCandidate``).
  2. ``render_set_of_mark_overlay()`` renders high-contrast numbered tags
     (``[1]``, ``[2]``, ...) onto the RGB image.
  3. An LLM/VLM (or deterministic selector) chooses ONLY discrete mark IDs
     from the candidate list — never raw hallucinated pixel coordinates.
  4. ``parse_and_validate_som_selection()`` enforces fail-closed ID membership,
     confidence thresholds, and abstention, then emits a typed ``TargetEstimate``
     ready for downstream metric planning and safety checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from .alignment import TargetEstimate
from .contracts import sha256_of

SOM_CANDIDATE_SCHEMA = "action_harness.som_candidate.v1"
SOM_SELECTION_SCHEMA = "action_harness.som_selection.v1"


@dataclass(frozen=True)
class SoMCandidate:
    """One segmented manipulable object or named destination slot for Set-of-Mark prompting."""

    mark_id: int
    kind: str  # "object" | "slot"
    label: str
    bbox_xywh: tuple[int, int, int, int]
    centroid_uv: tuple[float, float]
    base_uv: tuple[float, float]
    area_px: int
    world_xyz_m: tuple[float, float, float] | None = None
    confidence: float = 0.85
    camera_id: str = "overhead"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema: str = SOM_CANDIDATE_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mark_id": int(self.mark_id),
            "kind": self.kind,
            "label": self.label,
            "bbox_xywh": [int(v) for v in self.bbox_xywh],
            "centroid_uv": [round(float(self.centroid_uv[0]), 1), round(float(self.centroid_uv[1]), 1)],
            "base_uv": [round(float(self.base_uv[0]), 1), round(float(self.base_uv[1]), 1)],
            "area_px": int(self.area_px),
            "world_xyz_m": (
                None if self.world_xyz_m is None else [round(float(v), 5) for v in self.world_xyz_m]
            ),
            "confidence": round(float(self.confidence), 4),
            "camera_id": self.camera_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SoMSelection:
    """Validated discrete Set-of-Mark choice returned by an LLM/VLM proposer."""

    pick_mark_id: int | None
    place_slot_id: int | None
    grasp_intent: str
    confidence: float
    rationale: str
    abstained: bool
    abstention_reason: str | None = None
    raw_response_sha256: str = ""
    proposer_id: str = "unknown"
    schema: str = SOM_SELECTION_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pick_mark_id": self.pick_mark_id,
            "place_slot_id": self.place_slot_id,
            "grasp_intent": self.grasp_intent,
            "confidence": round(float(self.confidence), 4),
            "rationale": self.rationale,
            "abstained": bool(self.abstained),
            "abstention_reason": self.abstention_reason,
            "raw_response_sha256": self.raw_response_sha256,
            "proposer_id": self.proposer_id,
        }


def render_set_of_mark_overlay(
    image_bgr: np.ndarray,
    candidates: Sequence[SoMCandidate],
    *,
    highlight_pick_id: int | None = None,
    highlight_slot_id: int | None = None,
) -> np.ndarray:
    """Render high-contrast numbered Set-of-Mark badges onto a copy of ``image_bgr``."""
    vis = np.asarray(image_bgr, dtype=np.uint8).copy()
    h_img, w_img = vis.shape[:2]
    for cand in candidates:
        x, y, w, h = cand.bbox_xywh
        cx, cy = int(round(cand.centroid_uv[0])), int(round(cand.centroid_uv[1]))
        is_slot = cand.kind == "slot"
        if highlight_pick_id is not None and cand.mark_id == highlight_pick_id:
            color = (0, 255, 0)
            thick = 3
        elif highlight_slot_id is not None and cand.mark_id == highlight_slot_id:
            color = (255, 255, 0)
            thick = 3
        elif is_slot:
            color = (80, 220, 120)
            thick = 2
        else:
            color = (0, 220, 255)
            thick = 2

        if w > 0 and h > 0:
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, thick)
        cv2.circle(vis, (cx, cy), 4, color, -1)

        tag = f"[{cand.mark_id}]"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.65
        (tw, th), baseline = cv2.getTextSize(tag, font, scale, 2)
        pad = 4
        # Place pill directly above bbox (fallback below if near top edge)
        tx = max(2, min(w_img - tw - 2 * pad - 2, cx - (tw // 2) - pad))
        ty = y - th - 2 * pad - 4
        if ty < 2:
            ty = min(h_img - th - 2 * pad - 2, y + h + 4)
        cv2.rectangle(
            vis,
            (tx, ty),
            (tx + tw + 2 * pad, ty + th + baseline + pad),
            (18, 18, 18),
            -1,
        )
        cv2.rectangle(
            vis,
            (tx, ty),
            (tx + tw + 2 * pad, ty + th + baseline + pad),
            color,
            1,
        )
        cv2.putText(
            vis,
            tag,
            (tx + pad, ty + th + pad // 2),
            font,
            scale,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


def build_som_prompt_payload(
    candidates: Sequence[SoMCandidate],
    task_instruction: str,
) -> dict[str, Any]:
    """Build a structured VLM/LLM prompt requiring discrete mark ID selection only."""
    obj_rows = [
        {
            "mark_id": c.mark_id,
            "label": c.label,
            "centroid_uv": [round(float(c.centroid_uv[0]), 1), round(float(c.centroid_uv[1]), 1)],
            "world_xy_mm": (
                None
                if c.world_xyz_m is None
                else [round(float(c.world_xyz_m[0]) * 1e3, 1), round(float(c.world_xyz_m[1]) * 1e3, 1)]
            ),
            "confidence": round(float(c.confidence), 3),
        }
        for c in candidates
        if c.kind == "object"
    ]
    slot_rows = [
        {
            "mark_id": c.mark_id,
            "label": c.label,
            "centroid_uv": [round(float(c.centroid_uv[0]), 1), round(float(c.centroid_uv[1]), 1)],
            "world_xy_mm": (
                None
                if c.world_xyz_m is None
                else [round(float(c.world_xyz_m[0]) * 1e3, 1), round(float(c.world_xyz_m[1]) * 1e3, 1)]
            ),
        }
        for c in candidates
        if c.kind == "slot"
    ]
    return {
        "task_instruction": str(task_instruction),
        "rules": [
            "Select ONLY from the provided discrete mark_id integers.",
            "NEVER invent pixel coordinates or mark_ids not listed in objects/slots.",
            "If the requested object or safe destination is ambiguous or missing, set abstain=true with a short abstention_reason.",
        ],
        "objects": obj_rows,
        "slots": slot_rows,
        "required_output_schema": {
            "pick_mark_id": "int | null",
            "place_slot_id": "int | null",
            "grasp_intent": "pick_and_place | pick_only",
            "confidence": "float in [0.0, 1.0]",
            "rationale": "short string",
            "abstain": "bool",
            "abstention_reason": "string | null",
        },
    }


def parse_and_validate_som_selection(
    raw_response: str | Mapping[str, Any],
    candidates: Sequence[SoMCandidate],
    *,
    require_place_slot: bool = False,
    min_confidence: float = 0.45,
    proposer_id: str = "vlm_som_proposer",
) -> SoMSelection:
    """Fail-closed validation of an LLM/VLM Set-of-Mark JSON selection."""
    if isinstance(raw_response, str):
        raw_sha = sha256_of({"raw_text": raw_response})
        text = raw_response.strip()
        if text.startswith("```"):
            lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
            text = "\n".join(lines).strip()
        try:
            payload = json.loads(text)
        except Exception as exc:
            return SoMSelection(
                pick_mark_id=None,
                place_slot_id=None,
                grasp_intent="pick_and_place",
                confidence=0.0,
                rationale="",
                abstained=True,
                abstention_reason=f"invalid_json_response:{type(exc).__name__}",
                raw_response_sha256=raw_sha,
                proposer_id=proposer_id,
            )
    elif isinstance(raw_response, Mapping):
        payload = dict(raw_response)
        raw_sha = sha256_of(payload)
    else:
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent="pick_and_place",
            confidence=0.0,
            rationale="",
            abstained=True,
            abstention_reason="unsupported_response_type",
            raw_response_sha256="",
            proposer_id=proposer_id,
        )

    if not isinstance(payload, Mapping):
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent="pick_and_place",
            confidence=0.0,
            rationale="",
            abstained=True,
            abstention_reason="response_not_object",
            raw_response_sha256=raw_sha,
            proposer_id=proposer_id,
        )

    conf = float(payload.get("confidence", 0.0) or 0.0)
    rationale = str(payload.get("rationale", ""))
    intent = str(payload.get("grasp_intent", "pick_and_place"))

    if bool(payload.get("abstain", False)):
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent=intent,
            confidence=conf,
            rationale=rationale,
            abstained=True,
            abstention_reason=str(payload.get("abstention_reason") or "proposer_abstained"),
            raw_response_sha256=raw_sha,
            proposer_id=proposer_id,
        )

    if not np.isfinite(conf) or conf < float(min_confidence):
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent=intent,
            confidence=max(0.0, conf) if np.isfinite(conf) else 0.0,
            rationale=rationale,
            abstained=True,
            abstention_reason=f"low_selection_confidence({conf:.3f} < {min_confidence:.3f})",
            raw_response_sha256=raw_sha,
            proposer_id=proposer_id,
        )

    valid_obj_ids = {int(c.mark_id) for c in candidates if c.kind == "object"}
    valid_slot_ids = {int(c.mark_id) for c in candidates if c.kind == "slot"}

    raw_pick = payload.get("pick_mark_id")
    if raw_pick is None or isinstance(raw_pick, bool):
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent=intent,
            confidence=conf,
            rationale=rationale,
            abstained=True,
            abstention_reason="missing_pick_mark_id",
            raw_response_sha256=raw_sha,
            proposer_id=proposer_id,
        )
    try:
        pick_id = int(raw_pick)
    except Exception:
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent=intent,
            confidence=conf,
            rationale=rationale,
            abstained=True,
            abstention_reason=f"non_integer_pick_mark_id:{raw_pick!r}",
            raw_response_sha256=raw_sha,
            proposer_id=proposer_id,
        )
    if pick_id not in valid_obj_ids:
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent=intent,
            confidence=conf,
            rationale=rationale,
            abstained=True,
            abstention_reason=f"hallucinated_pick_mark_id:{pick_id} not in {sorted(valid_obj_ids)}",
            raw_response_sha256=raw_sha,
            proposer_id=proposer_id,
        )

    raw_slot = payload.get("place_slot_id")
    slot_id: int | None = None
    if raw_slot is not None and not isinstance(raw_slot, bool):
        try:
            slot_id = int(raw_slot)
        except Exception:
            return SoMSelection(
                pick_mark_id=None,
                place_slot_id=None,
                grasp_intent=intent,
                confidence=conf,
                rationale=rationale,
                abstained=True,
                abstention_reason=f"non_integer_place_slot_id:{raw_slot!r}",
                raw_response_sha256=raw_sha,
                proposer_id=proposer_id,
            )
        if slot_id not in valid_slot_ids:
            return SoMSelection(
                pick_mark_id=None,
                place_slot_id=None,
                grasp_intent=intent,
                confidence=conf,
                rationale=rationale,
                abstained=True,
                abstention_reason=f"hallucinated_place_slot_id:{slot_id} not in {sorted(valid_slot_ids)}",
                raw_response_sha256=raw_sha,
                proposer_id=proposer_id,
            )
    elif require_place_slot:
        return SoMSelection(
            pick_mark_id=None,
            place_slot_id=None,
            grasp_intent=intent,
            confidence=conf,
            rationale=rationale,
            abstained=True,
            abstention_reason="missing_required_place_slot_id",
            raw_response_sha256=raw_sha,
            proposer_id=proposer_id,
        )

    return SoMSelection(
        pick_mark_id=pick_id,
        place_slot_id=slot_id,
        grasp_intent=intent,
        confidence=conf,
        rationale=rationale,
        abstained=False,
        abstention_reason=None,
        raw_response_sha256=raw_sha,
        proposer_id=proposer_id,
    )


class SetOfMarkSelector:
    """Two-layer Set-of-Mark selector binding discrete VLM choices to metric TargetEstimates."""

    def __init__(
        self,
        proposer_fn: Callable[[np.ndarray, Mapping[str, Any]], str | Mapping[str, Any]],
        *,
        proposer_id: str = "vlm_som_proposer",
        min_confidence: float = 0.45,
    ) -> None:
        self.proposer_fn = proposer_fn
        self.proposer_id = str(proposer_id)
        self.min_confidence = float(min_confidence)

    def select(
        self,
        image_bgr: np.ndarray,
        candidates: Sequence[SoMCandidate],
        task_instruction: str,
        *,
        calibration_id: str | None = None,
        calibration_sha256: str | None = None,
        uncertainty_mm: float | None = None,
        observed_monotonic_s: float | None = None,
        require_place_slot: bool = False,
    ) -> tuple[SoMSelection, TargetEstimate | None, SoMCandidate | None, np.ndarray]:
        """Run Set-of-Mark rendering, VLM selection, validation, and grounded TargetEstimate emission."""
        overlay = render_set_of_mark_overlay(image_bgr, candidates)
        prompt = build_som_prompt_payload(candidates, task_instruction)
        raw = self.proposer_fn(overlay, prompt)
        selection = parse_and_validate_som_selection(
            raw,
            candidates,
            require_place_slot=require_place_slot,
            min_confidence=self.min_confidence,
            proposer_id=self.proposer_id,
        )
        if selection.abstained or selection.pick_mark_id is None:
            return selection, None, None, overlay

        by_id = {int(c.mark_id): c for c in candidates}
        pick_cand = by_id[int(selection.pick_mark_id)]
        slot_cand = by_id.get(int(selection.place_slot_id)) if selection.place_slot_id is not None else None
        highlighted = render_set_of_mark_overlay(
            image_bgr,
            candidates,
            highlight_pick_id=selection.pick_mark_id,
            highlight_slot_id=selection.place_slot_id,
        )

        obs_t = time.monotonic() if observed_monotonic_s is None else float(observed_monotonic_s)
        if pick_cand.world_xyz_m is None:
            # Fail-closed: semantic choice without metric grounding cannot produce a metric TargetEstimate
            est = TargetEstimate(
                target_id=pick_cand.label,
                pose_world_m=(0.0, 0.0, 0.0),
                frame_id="world",
                source_method="set_of_mark_vlm_ungrounded",
                confidence=0.0,
                uncertainty_mm=None,
                reprojection_error_px=None,
                observed_monotonic_s=obs_t,
                max_age_s=60.0,
                calibration_id=calibration_id,
                calibration_sha256=calibration_sha256,
                image_observations={pick_cand.camera_id: pick_cand.centroid_uv},
                abstention_reason="selected_candidate_missing_world_xyz_m",
            )
            return selection, est, slot_cand, highlighted

        eff_conf = float(min(selection.confidence, pick_cand.confidence))
        est = TargetEstimate(
            target_id=pick_cand.label,
            pose_world_m=pick_cand.world_xyz_m,
            frame_id="world",
            source_method="set_of_mark_vlm_grounded",
            confidence=eff_conf,
            uncertainty_mm=uncertainty_mm,
            reprojection_error_px=None,
            observed_monotonic_s=obs_t,
            max_age_s=60.0,
            calibration_id=calibration_id,
            calibration_sha256=calibration_sha256,
            image_observations={pick_cand.camera_id: pick_cand.centroid_uv},
            abstention_reason=None,
        )
        return selection, est, slot_cand, highlighted
