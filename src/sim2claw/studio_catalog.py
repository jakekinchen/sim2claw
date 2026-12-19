"""Read-only catalog adapters for the sim2claw browser studio."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Iterable

from .hil_publication import verify_hil_publication
from .learning_factory_artifacts import sha256_file
from .paths import REPO_ROOT
from .studio_private_releases import (
    build_calibration_assets,
    build_physical_release_episodes,
    verify_private_media_descriptor,
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _is_sha256(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _title(identifier: str) -> str:
    return " ".join(part.capitalize() for part in identifier.replace("-", "_").split("_") if part)


def _iso_timestamp(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    except OSError:
        return None


def media_token(path: Path, repo_root: Path = REPO_ROOT) -> str:
    relative = path.resolve().relative_to(repo_root.resolve()).as_posix()
    return base64.urlsafe_b64encode(relative.encode("utf-8")).decode("ascii").rstrip("=")


def media_url(path: Path, repo_root: Path = REPO_ROOT) -> str:
    return f"/media/{media_token(path, repo_root)}"


PRIVATE_RELEASE_PREFIX = Path("artifacts/private/releases")
GENERATED_MEDIA_ROOTS = frozenset({"outputs", "datasets", "runs"})
RANKED_GRASP_PUBLICATION_ROOT = Path(
    "src/sim2claw/studio_web/publication/pawn_bg_ranked_grasp_v1"
)
RANKED_GRASP_OUTPUT_ROOT = Path("outputs/pawn_bg_ranked_grasp_gallery_v1")
RANKED_GRASP_PUBLICATION_SCHEMA = (
    "sim2claw.pawn_bg_ranked_grasp_publication_bundle.v1"
)
PHYSICAL_EPISODE_LIBRARY_TASK = "physical_pawn_episode_library_v1"
COMPARISON_SCHEMA_VERSION = "sim2claw.studio_episode_comparison.v1"
PHASE_A_COMPARISON_RECEIPT = "phase_a_comparison_receipt.json"
CURRENT_MEASUREMENT_TASK = "current_100mm_measurement_v1"
DUAL_CAMERA_CAPTURE_SCHEMA = "sim2claw.dual_camera_physical_replay_capture.v1"
DUAL_CAMERA_STUDIO_RECEIPT_SCHEMA = (
    "sim2claw.studio_dual_camera_browser_projection.v1"
)
PHYSICAL_CANARY_RECEIPT_SCHEMA = "sim2claw.physical_canary_execution_receipt.v1"
PHYSICAL_CANARY_PACKET_SCHEMA = "sim2claw.physical_canary_packet.v1"
PHYSICAL_CANARY_TASK = "physical_canary_follower_only_v1"
BIDIRECTIONAL_TERMINAL_TASK = "bidirectional_pawn_push_terminal_boundary_v1"


def _media_relative_path(token: str) -> Path:
    padding = "=" * (-len(token) % 4)
    try:
        relative = base64.urlsafe_b64decode(token + padding).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("invalid media token") from error
    if "\x00" in relative or "\\" in relative:
        raise ValueError("invalid media token")
    relative_path = Path(relative)
    if (
        relative_path.is_absolute()
        or not relative_path.parts
        or any(part in {"", ".", ".."} for part in relative_path.parts)
    ):
        raise ValueError("media path is outside generated artifact storage")
    is_generated = relative_path.parts[0] in GENERATED_MEDIA_ROOTS
    is_private_release = relative_path.is_relative_to(PRIVATE_RELEASE_PREFIX)
    if not is_generated and not is_private_release:
        raise ValueError("media path is outside generated artifact storage")
    suffix = relative_path.suffix.lower()
    if suffix not in {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".mp4",
        ".webm",
        ".ply",
        ".json",
    }:
        raise ValueError("media type is not allowed")
    if suffix == ".json" and not (
        relative_path.name
        in {"state_trace.json", "sim_replay_state_trace.json", "scene_manifest.json"}
        or (
            relative_path.parent.name == "state_traces"
            and relative_path.name.startswith("episode_")
        )
    ):
        raise ValueError("JSON media is limited to episode state traces")
    return relative_path


def _open_relative_no_follow(repo_root: Path, relative: Path) -> int:
    """Open each path component with no-follow semantics and return one file FD."""

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory_fd = os.open(repo_root, directory_flags)
    try:
        for part in relative.parts[:-1]:
            next_fd = os.open(part, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        return os.open(relative.name, file_flags, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)


def open_media_token(
    token: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[Path, BinaryIO, os.stat_result]:
    """Open, admit, and return the exact descriptor that the server will stream."""

    relative = _media_relative_path(token)
    try:
        fd = _open_relative_no_follow(repo_root, relative)
    except OSError as error:
        raise ValueError("media file is unavailable") from error
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError("media file is not regular")
        if relative.is_relative_to(PRIVATE_RELEASE_PREFIX):
            if not verify_private_media_descriptor(repo_root, relative, fd):
                raise ValueError(
                    "private media is not admitted by a verified release manifest"
                )
            file_stat = os.fstat(fd)
        handle = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise
    return repo_root / relative, handle, file_stat


def resolve_media_token(token: str, repo_root: Path = REPO_ROOT) -> Path:
    path, handle, _ = open_media_token(token, repo_root)
    handle.close()
    return path


def _inspection(path: Path, repo_root: Path) -> dict[str, Any] | None:
    trace = _read_json(path)
    if trace.get("schema_version") != "sim2claw.mujoco_body_state_trace.v1":
        return None
    scene = trace.get("scene", {})
    return {
        "kind": "threejs_state_trace",
        "trace_url": media_url(path, repo_root),
        "scene_url": str(
            scene.get("manifest_url")
            or f"/api/scene?layout={scene.get('piece_layout', 'standard')}"
        ),
        "frame_count": int(trace.get("frame_count") or 0),
        "fps": float(trace.get("fps") or 0),
        "duration_seconds": float(trace.get("duration_seconds") or 0),
        "physics_authority": "mujoco",
        "renderer_authority": "inspection_only",
    }


def _receipt_inspection(
    path: Path,
    repo_root: Path,
    receipt: dict[str, Any],
) -> dict[str, Any] | None:
    """Build a catalog row from a replay receipt without reparsing its trace.

    Physical replay traces can contain hundreds of complete MuJoCo body states.
    Their producer writes the immutable listing fields and trace digest into the
    adjacent receipt, so the frequently-polled catalog can stay lightweight.
    The browser still fetches and validates the complete trace when selected.
    """

    if not path.is_file():
        return None
    if receipt.get("state_trace_schema_version") != "sim2claw.mujoco_body_state_trace.v1":
        return None
    try:
        frame_count = int(receipt.get("state_trace_frame_count") or 0)
        fps = float(receipt.get("state_trace_fps") or 0)
        duration = float(receipt.get("state_trace_duration_seconds") or 0)
    except (TypeError, ValueError):
        return None
    trace_sha256 = str(receipt.get("state_trace_sha256") or "")
    if frame_count < 1 or fps <= 0 or not _is_sha256(trace_sha256):
        return None
    piece_layout = str(receipt.get("state_trace_piece_layout") or "standard")
    manifest_url = str(
        receipt.get("state_trace_manifest_url")
        or f"/api/scene?layout={piece_layout}"
    )
    return {
        "kind": "threejs_state_trace",
        "trace_url": media_url(path, repo_root),
        "scene_url": manifest_url,
        "frame_count": frame_count,
        "fps": fps,
        "duration_seconds": duration,
        "physics_authority": "mujoco",
        "renderer_authority": "inspection_only",
    }


def _verified_physical_sim_replay(
    source_receipt_path: Path,
    source_receipt: dict[str, Any],
    recording_id: str,
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Admit one adjacent command replay as local simulator diagnostics only."""

    replay_receipt_path = source_receipt_path.parent / "sim_replay_receipt.json"
    replay_receipt = _read_json(replay_receipt_path)
    samples_path = source_receipt_path.parent / "samples.jsonl"
    if (
        replay_receipt.get("schema_version")
        != "sim2claw.physical_command_sim_replay.v1"
        or replay_receipt.get("source_recording_id") != recording_id
        or replay_receipt.get("comparison_scope")
        != "joint_space_command_response_only"
        or replay_receipt.get("learned_policy_verified") is not False
        or replay_receipt.get("object_or_contact_dynamics_verified") is not False
        or replay_receipt.get("task_success_verified") is not False
        or not samples_path.is_file()
    ):
        return {}, None

    source_samples_sha256 = str(source_receipt.get("samples_sha256") or "")
    try:
        observed_samples_sha256 = hashlib.sha256(samples_path.read_bytes()).hexdigest()
        sample_count = int(replay_receipt.get("sample_count") or 0)
        source_sample_count = int(source_receipt.get("sample_count") or 0)
    except (OSError, TypeError, ValueError):
        return {}, None
    if (
        not _is_sha256(source_samples_sha256)
        or observed_samples_sha256 != source_samples_sha256
        or replay_receipt.get("source_samples_sha256") != source_samples_sha256
        or sample_count < 1
        or (source_sample_count > 0 and sample_count != source_sample_count)
    ):
        return {}, None

    def adjacent_file(field: str, default: str) -> Path | None:
        value = str(replay_receipt.get(field) or default)
        if not value or Path(value).name != value:
            return None
        candidate = source_receipt_path.parent / value
        return candidate if candidate.is_file() else None

    state_trace_path = adjacent_file(
        "state_trace_path",
        "sim_replay_state_trace.json",
    )
    response_trace_path = adjacent_file("trace_path", "sim_replay_trace.jsonl")
    if state_trace_path is None or response_trace_path is None:
        return {}, None
    try:
        state_trace_sha256 = hashlib.sha256(state_trace_path.read_bytes()).hexdigest()
        response_trace_sha256 = hashlib.sha256(response_trace_path.read_bytes()).hexdigest()
    except OSError:
        return {}, None
    if (
        state_trace_sha256 != replay_receipt.get("state_trace_sha256")
        or response_trace_sha256 != replay_receipt.get("trace_sha256")
        or int(replay_receipt.get("state_trace_frame_count") or 0) != sample_count
    ):
        return {}, None

    inspection = _receipt_inspection(state_trace_path, repo_root, replay_receipt)
    if inspection is None:
        return {}, None
    return replay_receipt, inspection


def _verified_phase_a_comparison(
    source_receipt_path: Path,
    source_receipt: dict[str, Any],
    recording_id: str,
) -> dict[str, Any]:
    """Admit one adjacent, hash-bound REAL-to-SIM comparison artifact."""

    path = source_receipt_path.parent / PHASE_A_COMPARISON_RECEIPT
    comparison = _read_json(path)
    selected = _as_mapping(comparison.get("selected_source"))
    outputs = _as_mapping(comparison.get("outputs"))
    evaluator = _as_mapping(comparison.get("evaluator"))
    visual = _as_mapping(comparison.get("visual_twin"))
    physics = _as_mapping(comparison.get("physics_replay"))
    if (
        comparison.get("schema_version") != COMPARISON_SCHEMA_VERSION
        or comparison.get("phase") != "A_real_to_sim"
        or selected.get("recording_id") != recording_id
        or selected.get("source_receipt_sha256")
        != sha256_file(source_receipt_path)
        or selected.get("samples_sha256")
        != source_receipt.get("samples_sha256")
        or evaluator.get("phase_a_artifact_passed") is not True
        or evaluator.get("physics_lane_fail_closed") is not True
        or evaluator.get("physics_task_success") is not False
        or visual.get("available") is not True
        or visual.get("physics_authority") is not False
        or physics.get("available") is not False
        or physics.get("fail_closed") is not True
        or physics.get("simulator_applied_action_sha256") is not None
    ):
        return {}

    for path_field, digest_field in (
        ("comparison_video_path", "comparison_video_sha256"),
        ("poster_path", "poster_sha256"),
        ("kinematic_state_trace_path", "kinematic_state_trace_sha256"),
    ):
        value = str(outputs.get(path_field) or "")
        digest = str(outputs.get(digest_field) or "")
        if not value or Path(value).name != value or not _is_sha256(digest):
            return {}
        artifact = source_receipt_path.parent / value
        if not artifact.is_file() or sha256_file(artifact) != digest:
            return {}
    return comparison


def _proof_label(proof_class: str) -> str:
    labels = {
        "simulation_learned_policy": "Learned policy · simulation",
        "simulation_learned_policy_episode": "Learned policy · held-out simulation",
        "simulation_scripted_grasp_probe": "Scripted probe · simulation",
        "physical_source_simulation_command_replay": (
            "Physical source · simulator command replay"
        ),
        "retained_action_frozen_simulation_replay": (
            "Action-frozen teleop replay · simulation"
        ),
        "simulation_synthetic_vla_demonstration": "Synthetic VLA demonstrations",
        "simulation_synthetic_vla_demonstration_dataset": (
            "Evaluator-accepted synthetic demonstrations"
        ),
        "physical_teleoperation_source_unqualified": (
            "Physical source · recorded, not admitted"
        ),
        "physical_canary_observation": (
            "Physical canary · receipt-verified observation"
        ),
        "owner_provided_monocular_video": "Robo Scanner · owner video",
        "monocular_video_relative_scale_3dgs": "Robo Scanner · visual 3DGS",
    }
    return labels.get(proof_class, proof_class.replace("_", " ").capitalize())


def _phase_segments(contract: dict[str, Any]) -> list[dict[str, Any]]:
    episode = contract.get("episode", {})
    raw = episode.get("phase_physics_steps") or episode.get("phase_control_steps") or {}
    if not isinstance(raw, dict) or not raw:
        return []
    values = [(str(name), max(0, int(value))) for name, value in raw.items()]
    total = sum(value for _, value in values)
    if total <= 0:
        return []
    cursor = 0
    segments: list[dict[str, Any]] = []
    for name, value in values:
        segments.append(
            {
                "name": name.replace("_", " ").capitalize(),
                "start": cursor / total,
                "end": (cursor + value) / total,
            }
        )
        cursor += value
    return segments


def _local_outputs(repo_root: Path, pattern: str) -> list[Path]:
    outputs = repo_root / "outputs"
    root = repo_root.resolve()
    if not outputs.resolve().is_relative_to(root):
        return []
    return sorted(p for p in outputs.glob(pattern) if p.resolve().is_relative_to(root))


def _ranked_grasp_episodes(
    repo_root: Path,
    *,
    _gallery_override: tuple[Path, dict[str, Any]] | None = None,
    _include_generated_alternates: bool = True,
    _include_binding_sources: bool = False,
) -> list[dict[str, Any]]:
    """Prefer the tracked publication bundle, with generated output fallback."""

    gallery: dict[str, Any] = {}
    gallery_path = Path()
    publication_bundle = False
    if _gallery_override is not None:
        gallery_path, gallery = _gallery_override
    else:
        for relative_root, is_publication in (
            (RANKED_GRASP_PUBLICATION_ROOT, True),
            (RANKED_GRASP_OUTPUT_ROOT, False),
        ):
            candidate = repo_root / relative_root / "gallery_manifest.json"
            candidate_gallery = _read_json(candidate)
            if (
                candidate_gallery.get("schema_version")
                != "sim2claw.pawn_bg_ranked_grasp_gallery.v1"
            ):
                continue
            if is_publication:
                bundle = candidate_gallery.get("publication_bundle")
                rows = candidate_gallery.get("episodes")
                if (
                    not isinstance(bundle, dict)
                    or bundle.get("schema_version")
                    != RANKED_GRASP_PUBLICATION_SCHEMA
                    or bundle.get("source_actions_modified") is not False
                    or bundle.get("physical_authority") is not False
                    or not isinstance(rows, list)
                    or len(rows) != 7
                    or bundle.get("action_array_sha256_by_rank")
                    != [
                        row.get("action_array_sha256")
                        for row in rows
                        if isinstance(row, dict)
                    ]
                    or any(
                        not isinstance(row, dict)
                        or not _is_sha256(row.get("action_array_sha256"))
                        or not _is_sha256(row.get("episode_probe_receipt_sha256"))
                        or not isinstance(row.get("state_trace"), dict)
                        or not _is_sha256(
                            row["state_trace"].get("state_trace_sha256")
                        )
                        for row in rows
                    )
                ):
                    continue
            gallery = candidate_gallery
            gallery_path = candidate
            publication_bundle = is_publication
            break
    if not gallery:
        return []

    allowed_asset_root = gallery_path.parent.resolve()
    static_root = (repo_root / "src/sim2claw/studio_web").resolve()
    # Offloaded galleries can resolve outside the roots served by Studio.
    served_root = static_root if publication_bundle else repo_root.resolve()
    if not allowed_asset_root.is_relative_to(served_root):
        return []
    task_id = str(gallery.get("task_id") or "pawn_bg_ranked_grasp_v3")
    proof_class = str(
        gallery.get("proof_class") or "retained_action_frozen_simulation_replay"
    )
    episodes: list[dict[str, Any]] = []
    for row in gallery.get("episodes", []):
        if not isinstance(row, dict):
            continue
        artifact = row.get("state_trace")
        metrics = row.get("metrics")
        if not isinstance(artifact, dict) or not isinstance(metrics, dict):
            continue
        trace_value = Path(str(artifact.get("state_trace_path") or ""))
        manifest_value = Path(str(artifact.get("scene_manifest_path") or ""))
        if trace_value.is_absolute() or manifest_value.is_absolute():
            continue
        trace_path = (repo_root / trace_value).resolve()
        manifest_path = (repo_root / manifest_value).resolve()
        if (
            not trace_path.is_relative_to(allowed_asset_root)
            or not manifest_path.is_relative_to(allowed_asset_root)
            or not trace_path.is_file()
            or not manifest_path.is_file()
        ):
            continue
        if publication_bundle:
            trace_url = f"/{trace_path.relative_to(static_root).as_posix()}"
            scene_url = f"/{manifest_path.relative_to(static_root).as_posix()}"
        else:
            trace_url = media_url(trace_path, repo_root)
            scene_url = media_url(manifest_path, repo_root)
        rank = int(row.get("rank") or len(episodes) + 1)
        strict_success = bool(row.get("task_consequence_success"))
        lift_and_transport = bool(row.get("lift_and_transport"))
        lifted = bool(row.get("piece_lifted"))
        outcome = str(row.get("relative_success_label") or "Partial replay")
        status = "passed" if strict_success else "partial" if lifted else "near-miss"
        catalog_episode = {
                "id": f"{task_id}:rank-{rank:02d}",
                "task_id": task_id,
                "title": f"Rank {rank:02d} · {row.get('move_label', 'Pawn move')}",
                "subtitle": str(row.get("relative_success_summary") or outcome),
                "sequence": rank,
                "rank": rank,
                "status": status,
                "evaluator_verdict": "passed" if strict_success else "failed",
                "terminal_outcome": (
                    "strict_task_success"
                    if strict_success
                    else "lift_and_transport"
                    if lift_and_transport
                    else "piece_lifted"
                    if lifted
                    else "qualified_bilateral_contact_near_miss"
                ),
                "proof_class": proof_class,
                "proof_label": _proof_label(proof_class),
                "physical_authority": False,
                "frame_count": int(artifact.get("frame_count") or 0),
                "fps": float(artifact.get("fps") or 0),
                "duration_seconds": float(artifact.get("duration_seconds") or 0),
                "recorded_at": gallery.get("created_at")
                or _iso_timestamp(gallery_path),
                "media": {"kind": "none"},
                "camera": "interactive 3D",
                "inspection": {
                    "kind": "threejs_state_trace",
                    "trace_url": trace_url,
                    "scene_url": scene_url,
                    "frame_count": int(artifact.get("frame_count") or 0),
                    "fps": float(artifact.get("fps") or 0),
                    "duration_seconds": float(artifact.get("duration_seconds") or 0),
                    "physics_authority": "mujoco",
                    "renderer_authority": "inspection_only",
                },
                "metrics": [
                    _metric("Outcome", outcome, tone="good" if lifted else "neutral"),
                    _metric(
                        "Peak rise",
                        round(
                            float(metrics.get("maximum_piece_rise_m", 0)) * 1000,
                            1,
                        ),
                        unit="mm",
                        tone="good" if lifted else "neutral",
                    ),
                    _metric(
                        "Transport",
                        round(
                            float(
                                metrics.get(
                                    "maximum_transport_progress_after_lift", 0
                                )
                            )
                            * 100,
                            1,
                        ),
                        unit="%",
                        tone="good" if lift_and_transport else "neutral",
                    ),
                    _metric(
                        "Retention",
                        round(
                            float(
                                metrics.get(
                                    "maximum_bilateral_lift_retention_seconds",
                                    0,
                                )
                            )
                            * 1000,
                            1,
                        ),
                        unit="ms",
                    ),
                    _metric(
                        "Slip",
                        round(
                            float(metrics.get("maximum_post_grasp_slip_m", 0))
                            * 1000,
                            1,
                        ),
                        unit="mm",
                    ),
                    _metric(
                        "Final target gap",
                        round(
                            float(metrics.get("final_target_distance_m", 0)) * 1000,
                            1,
                        ),
                        unit="mm",
                    ),
                    _metric(
                        "Joint RMS",
                        round(float(metrics.get("joint_rms_degrees", 0)), 3),
                        unit="deg",
                    ),
                    _metric(
                        "EE RMS",
                        round(float(metrics.get("ee_rms_m", 0)) * 1000, 2),
                        unit="mm",
                    ),
                ],
                "phases": row.get("phase_segments", []),
                "case_id": str(row.get("folder_label") or "pawn_move"),
                "source_recording_id": str(row.get("recording_id") or ""),
                "notes": (
                    f"{gallery.get('claim_boundary', '')} "
                    "The action array is byte-identical to the source teleoperation trace."
                ),
                "action_array_sha256": row.get("action_array_sha256"),
                "evidence_receipt": (
                    {
                        "path": row.get("episode_probe_receipt_path"),
                        "sha256": row.get("episode_probe_receipt_sha256"),
                    }
                    if publication_bundle
                    else None
                ),
                "state_trace_sha256": artifact.get("state_trace_sha256"),
                "relative_success_tier": row.get("relative_success_tier"),
                "gallery_source": (
                    "tracked_publication_bundle"
                    if publication_bundle
                    else "generated_output"
                ),
            }
        if publication_bundle and _include_binding_sources:
            catalog_episode["_binding_sources"] = {
                "evidence_receipt_path": row.get("episode_probe_receipt_path"),
                "state_trace_path": artifact.get("state_trace_path"),
            }
        episodes.append(catalog_episode)
    if _include_generated_alternates:
        selected_task_id = str(gallery.get("task_id") or "pawn_bg_ranked_grasp_v3")
        for alternate_path in _local_outputs(
            repo_root, "pawn_bg_ranked_grasp_gallery_*/gallery_manifest.json"
        ):
            if alternate_path.resolve() == gallery_path.resolve():
                continue
            alternate = _read_json(alternate_path)
            if (
                alternate.get("schema_version")
                != "sim2claw.pawn_bg_ranked_grasp_gallery.v1"
                or str(alternate.get("task_id") or "pawn_bg_ranked_grasp_v3")
                == selected_task_id
            ):
                continue
            episodes.extend(
                _ranked_grasp_episodes(
                    repo_root,
                    _gallery_override=(alternate_path, alternate),
                    _include_generated_alternates=False,
                    _include_binding_sources=_include_binding_sources,
                )
            )
    return episodes


def _task_role(contract: dict[str, Any]) -> str:
    model = contract.get("model", {})
    if isinstance(model, dict) and model.get("family"):
        return str(model["family"])
    act = contract.get("act", {})
    if isinstance(act, dict) and act:
        return "ACT policy"
    return "Simulation task"


def _task_description(contract: dict[str, Any]) -> str:
    cases = contract.get("training_cases")
    if isinstance(cases, list) and cases:
        return f"{len(cases)} instruction variants across a frozen synthetic demonstration set."
    scene = contract.get("scene", {})
    piece = scene.get("piece") if isinstance(scene, dict) else None
    if piece:
        return f"A frozen left-arm lift task for {_title(str(piece)).lower()}."
    return "A frozen simulation task contract."


def _metric(label: str, value: Any, *, unit: str = "", tone: str = "neutral") -> dict[str, Any]:
    return {"label": label, "value": value, "unit": unit, "tone": tone}


def _dataset_episodes(
    repo_root: Path,
    contracts: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    datasets_root = repo_root / "datasets"
    if not datasets_root.exists():
        return episodes
    for dataset in sorted(path for path in datasets_root.iterdir() if path.is_dir()):
        receipt = _read_json(dataset / "dataset_receipt.json")
        task_id = str(receipt.get("task_id") or dataset.name)
        contract = contracts.get(task_id, {})
        info = _read_json(dataset / "meta" / "info.json")
        fps = float(info.get("fps") or contract.get("episode", {}).get("sample_fps") or 0)
        rows = _read_jsonl(dataset / "meta" / "episodes.jsonl")
        videos = sorted(dataset.glob("videos/**/episode_*.mp4"))
        if not rows:
            rows = [
                {"episode_index": index, "length": None, "tasks": []}
                for index, _ in enumerate(videos)
            ]
        video_by_index = {
            int(path.stem.rsplit("_", 1)[-1]): path
            for path in videos
            if path.stem.rsplit("_", 1)[-1].isdigit()
        }
        evidence = {
            int(row.get("episode_index", -1)): row
            for row in receipt.get("episode_evidence", [])
            if isinstance(row, dict)
        }
        phases = _phase_segments(contract)
        for row in rows:
            index = int(row.get("episode_index", len(episodes)))
            video = video_by_index.get(index)
            if video is None or not video.is_file():
                continue
            proof_class = str(
                receipt.get("proof_class")
                or contract.get("proof_class")
                or "simulation_replay"
            )
            detail = evidence.get(index, {})
            verdict = detail.get("verdict", {}) if isinstance(detail, dict) else {}
            success = verdict.get("success")
            gates = verdict.get("gates", {}) if isinstance(verdict, dict) else {}
            final_xy = gates.get("final_xy_error", {}).get("measured")
            rise = gates.get("minimum_piece_rise", {}).get("measured")
            task_texts = row.get("tasks") if isinstance(row.get("tasks"), list) else []
            instruction = str(task_texts[0]) if task_texts else _title(task_id)
            frame_count = row.get("length")
            duration = float(frame_count) / fps if frame_count and fps else None
            trace_path = dataset / "state_traces" / f"episode_{index:06d}.json"
            inspection = _inspection(trace_path, repo_root) if trace_path.is_file() else None
            metrics = [
                _metric("Seed", detail.get("seed", "—")),
                _metric("Frames", frame_count or "—"),
            ]
            if final_xy is not None:
                metrics.append(
                    _metric(
                        "Final error",
                        round(float(final_xy) * 1000, 2),
                        unit="mm",
                        tone="good",
                    )
                )
            if rise is not None:
                metrics.append(
                    _metric(
                        "Peak lift",
                        round(float(rise) * 1000, 1),
                        unit="mm",
                        tone="good",
                    )
                )
            catalog_episode = {
                    "id": f"{task_id}:episode-{index:06d}",
                    "task_id": task_id,
                    "title": f"Episode {index + 1:02d}",
                    "subtitle": instruction,
                    "sequence": index,
                    "status": (
                        "passed"
                        if success is True
                        else "failed"
                        if success is False
                        else "recorded"
                    ),
                    "evaluator_verdict": (
                        "passed"
                        if success is True
                        else "failed"
                        if success is False
                        else None
                    ),
                    "terminal_outcome": (
                        verdict.get("terminal_outcome")
                        if isinstance(verdict, dict)
                        else None
                    ),
                    "proof_class": proof_class,
                    "proof_label": _proof_label(proof_class),
                    "physical_authority": False,
                    "frame_count": frame_count,
                    "fps": fps or None,
                    "duration_seconds": duration,
                    "recorded_at": _iso_timestamp(video),
                    "media": {"kind": "video", "url": media_url(video, repo_root)},
                    "camera": str(
                        contract.get("scene", {}).get("camera") or "workcell"
                    ),
                    "metrics": metrics,
                    "phases": phases,
                    "case_id": detail.get("case_id") if isinstance(detail, dict) else None,
                }
            if inspection is not None:
                catalog_episode["inspection"] = inspection
            episodes.append(catalog_episode)
    return episodes


def _act_episodes(
    repo_root: Path,
    contracts: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    for receipt_path in _local_outputs(repo_root, "**/evaluation_receipt.json"):
        receipt = _read_json(receipt_path)
        task_id = str(receipt.get("task_id") or receipt_path.parent.parent.name)
        contract = contracts.get(task_id, {})
        video_payload = receipt.get("artifacts", {}).get("video", {})
        video_path = (
            Path(str(video_payload.get("path", ""))).expanduser()
            if isinstance(video_payload, dict)
            else Path()
        )
        if video_path and not video_path.is_absolute():
            video_path = repo_root / video_path
        frames = sorted((receipt_path.parent / "frames").glob("*.png"))
        if video_path.is_file():
            media = {"kind": "video", "url": media_url(video_path, repo_root)}
        elif frames:
            media = {
                "kind": "frames",
                "urls": [media_url(path, repo_root) for path in frames],
                "fps": 10,
            }
        else:
            continue
        episode = receipt.get("episode", {})
        state_trace_value = receipt.get("artifacts", {}).get("state_trace")
        state_trace_path = Path(str(state_trace_value or "")).expanduser()
        if state_trace_path and not state_trace_path.is_absolute():
            state_trace_path = repo_root / state_trace_path
        inspection = (
            _inspection(state_trace_path, repo_root)
            if state_trace_path.is_file()
            else None
        )
        proof_class = str(receipt.get("proof_class") or "simulation_learned_policy_episode")
        success = receipt.get("success")
        metrics = [
            _metric("Seed", episode.get("seed", "—")),
            _metric(
                "Peak lift",
                round(float(episode.get("maximum_piece_rise_m", 0)) * 1000, 1),
                unit="mm",
                tone="good",
            ),
            _metric(
                "Final lift",
                round(float(episode.get("final_piece_rise_m", 0)) * 1000, 1),
                unit="mm",
                tone="good",
            ),
            _metric(
                "Contact",
                f"{float(episode.get('final_contact_fraction', 0)) * 100:.0f}%",
                tone="good",
            ),
        ]
        catalog_episode = {
                "id": f"{task_id}:held-out-{episode.get('seed', 'episode')}",
                "task_id": task_id,
                "title": "Held-out policy replay",
                "subtitle": (
                    f"{_title(str(episode.get('piece', 'piece')))} · "
                    f"seed {episode.get('seed', '—')}"
                ),
                "sequence": 10_000 + len(episodes),
                "status": "passed" if success is True else "failed",
                "evaluator_verdict": "passed" if success is True else "failed",
                "terminal_outcome": receipt.get("terminal_outcome"),
                "proof_class": proof_class,
                "proof_label": _proof_label(proof_class),
                "physical_authority": False,
                "frame_count": len(frames) or episode.get("control_steps"),
                "fps": 10 if frames else None,
                "duration_seconds": None,
                "recorded_at": _iso_timestamp(receipt_path),
                "media": media,
                "camera": str(contract.get("scene", {}).get("camera") or "workcell"),
                "metrics": metrics,
                "phases": _phase_segments(contract),
                "case_id": "held_out_evaluation",
            }
        if inspection is not None:
            catalog_episode["inspection"] = inspection
        episodes.append(catalog_episode)
    return episodes


def _grasp_episodes(repo_root: Path) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    for receipt_path in _local_outputs(repo_root, "**/grasp_probe_receipt.json"):
        receipt = _read_json(receipt_path)
        artifact_paths: list[Path] = []
        for value in receipt.get("artifacts", {}).values():
            path = Path(str(value)).expanduser()
            if not path.is_absolute():
                path = repo_root / path
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                artifact_paths.append(path)
        if not artifact_paths:
            continue
        phases = receipt.get("phases", [])
        phase_total = sum(int(row.get("steps", 0)) for row in phases if isinstance(row, dict))
        cursor = 0
        segments = []
        for row in phases:
            if not isinstance(row, dict) or phase_total <= 0:
                continue
            steps = int(row.get("steps", 0))
            segments.append(
                {
                    "name": _title(str(row.get("name", "phase"))),
                    "start": cursor / phase_total,
                    "end": (cursor + steps) / phase_total,
                }
            )
            cursor += steps
        proof_class = str(receipt.get("proof_class") or "simulation_scripted_grasp_probe")
        trace_value = receipt.get("artifacts", {}).get("state_trace")
        trace_path = Path(str(trace_value or "")).expanduser()
        if trace_path and not trace_path.is_absolute():
            trace_path = repo_root / trace_path
        inspection = _inspection(trace_path, repo_root) if trace_path.is_file() else None
        catalog_episode = {
                "id": "scripted_grasp_probe:latest",
                "task_id": "scripted_grasp_probe",
                "title": "Five-phase grasp probe",
                "subtitle": (
                    f"{_title(str(receipt.get('piece', 'piece')))} · "
                    f"{receipt.get('arm', 'left')} arm"
                ),
                "sequence": 20_000,
                "status": "passed" if receipt.get("success") else "failed",
                "terminal_outcome": "piece_lifted" if receipt.get("success") else "probe_failed",
                "proof_class": proof_class,
                "proof_label": _proof_label(proof_class),
                "physical_authority": False,
                "frame_count": len(artifact_paths),
                "fps": 1,
                "duration_seconds": float(len(artifact_paths)),
                "recorded_at": _iso_timestamp(receipt_path),
                "media": {
                    "kind": "frames",
                    "urls": [media_url(path, repo_root) for path in artifact_paths],
                    "fps": 1,
                },
                "camera": "workcell",
                "metrics": [
                    _metric(
                        "Rise",
                        round(float(receipt.get("piece_rise_m", 0)) * 1000, 1),
                        unit="mm",
                        tone="good",
                    ),
                    _metric(
                        "Lift contact",
                        f"{float(receipt.get('lift_contact_fraction', 0)) * 100:.0f}%",
                        tone="good",
                    ),
                    _metric("Phases", len(phases)),
                ],
                "phases": segments,
                "case_id": "scripted_probe",
            }
        if inspection is not None:
            catalog_episode["inspection"] = inspection
        episodes.append(catalog_episode)
    return episodes


def _bound_file(
    repo_root: Path,
    relative_value: Any,
    allowed_root: Path,
) -> Path | None:
    relative = Path(str(relative_value or ""))
    if not relative.parts or relative.is_absolute():
        return None
    resolved = (repo_root / relative).resolve()
    allowed = (repo_root / allowed_root).resolve()
    if not resolved.is_relative_to(allowed) or not resolved.is_file():
        return None
    return resolved


def _read_hash_bound_json(path: Path, expected_sha256: Any) -> dict[str, Any] | None:
    if not _is_sha256(expected_sha256):
        return None
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            return None
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _current_dual_camera_episodes(repo_root: Path) -> list[dict[str, Any]]:
    """Project the current owner-authorized capture without widening its claims."""

    project_state = _read_json(
        repo_root / "docs" / "autonomous-workflow" / "project_state.json"
    )
    transaction = project_state.get("current_100mm_measurement_transaction")
    if not isinstance(transaction, dict):
        return []
    declared = transaction.get("dual_camera_c2_c1_replay")
    if not isinstance(declared, dict):
        return []

    capture_digest = declared.get("final_capture_receipt_sha256")
    matching_receipts: list[Path] = []
    if _is_sha256(capture_digest):
        for candidate in sorted(
            (repo_root / "runs").glob(
                "current-100mm-measurement-*/episode-*/capture_receipt.json"
            )
        ):
            try:
                if hashlib.sha256(candidate.read_bytes()).hexdigest() == capture_digest:
                    matching_receipts.append(candidate)
            except OSError:
                continue
    if len(matching_receipts) != 1:
        return []

    capture_path = matching_receipts[0]
    capture = _read_hash_bound_json(capture_path, capture_digest)
    if (
        capture is None
        or capture.get("schema_version") != DUAL_CAMERA_CAPTURE_SCHEMA
        or capture.get("status") != "completed"
        or capture.get("physical_task_success_verified") is not False
        or capture.get("training_admission") is not False
        or capture.get("promotion_authority") is not False
        or capture.get("source_recording_id")
        != declared.get("source_recording_id")
        or capture.get("source_samples_sha256")
        != declared.get("source_samples_sha256")
        or capture.get("replay_receipt_sha256")
        != declared.get("final_replay_receipt_sha256")
    ):
        return []

    reports = capture.get("camera_reports")
    if not isinstance(reports, list):
        return []
    report_by_role: dict[str, dict[str, Any]] = {}
    for report in reports:
        if not isinstance(report, dict):
            return []
        role = str(report.get("role") or "")
        if role in report_by_role:
            return []
        report_by_role[role] = report
    required_roles = {"overhead_workspace", "wrist_gripper_upward"}
    if not required_roles.issubset(report_by_role):
        return []

    verified_media: dict[str, Path] = {}
    expected_media_digests = {
        "overhead_workspace": declared.get("overhead_video_sha256"),
        "wrist_gripper_upward": declared.get("wrist_video_sha256"),
    }
    for role in required_roles:
        report = report_by_role[role]
        name = Path(str(report.get("file") or ""))
        path = (capture_path.parent / name).resolve()
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return []
        if (
            name.name != str(report.get("file") or "")
            or not path.is_relative_to(capture_path.parent.resolve())
            or report.get("diagnostic_only") is not True
            or report.get("metric_depth") is not False
            or report.get("status") != "completed_full_timestamp_coverage"
            or digest != report.get("sha256")
            or digest != expected_media_digests[role]
        ):
            return []
        verified_media[role] = path

    replay_root = Path(str(capture.get("replay_run_directory") or "")).resolve()
    replay_path = replay_root / "replay_receipt.json"
    expected_runs_root = (repo_root / "runs").resolve()
    replay = _read_hash_bound_json(
        replay_path,
        declared.get("final_replay_receipt_sha256"),
    )
    if (
        not replay_root.is_relative_to(expected_runs_root)
        or replay is None
        or replay.get("schema_version")
        != "sim2claw.physical_trace_replay_attempt.v1"
        or replay.get("status") != "completed"
        or replay.get("source_recording_id")
        != declared.get("source_recording_id")
        or replay.get("source_samples_sha256")
        != declared.get("source_samples_sha256")
        or replay.get("source_trace_direction") != declared.get("source_direction")
        or replay.get("task_success_verified") is not False
        or replay.get("learned_policy_verified") is not False
        or replay.get("physical_follower_torque_enabled") is not False
    ):
        return []

    browser_receipt = _read_json(
        capture_path.parent / "studio_projection_receipt.json"
    )
    derivative = browser_receipt.get("wrist_browser_derivative")
    wrist_report = report_by_role["wrist_gripper_upward"]
    if (
        browser_receipt.get("schema_version")
        != DUAL_CAMERA_STUDIO_RECEIPT_SCHEMA
        or browser_receipt.get("capture_receipt_sha256") != capture_digest
        or not isinstance(derivative, dict)
        or derivative.get("source_file") != wrist_report.get("file")
        or derivative.get("source_sha256") != wrist_report.get("sha256")
        or derivative.get("operation") != "container_remux_h264_copy_to_mp4"
        or not _is_sha256(derivative.get("sha256"))
    ):
        return []
    derivative_name = Path(str(derivative.get("file") or ""))
    wrist_browser = (capture_path.parent / derivative_name).resolve()
    try:
        wrist_browser_digest = hashlib.sha256(wrist_browser.read_bytes()).hexdigest()
    except OSError:
        return []
    if (
        derivative_name.name != str(derivative.get("file") or "")
        or not wrist_browser.is_relative_to(capture_path.parent.resolve())
        or wrist_browser.suffix.lower() != ".mp4"
        or wrist_browser_digest != derivative.get("sha256")
    ):
        return []

    overhead = report_by_role["overhead_workspace"]
    wrist = report_by_role["wrist_gripper_upward"]
    overhead_end = float(
        _as_mapping(overhead.get("observed")).get("last_timestamp_seconds") or 0
    )
    wrist_end = float(
        _as_mapping(wrist.get("observed")).get("last_timestamp_seconds") or 0
    )
    duration = min(value for value in (overhead_end, wrist_end) if value > 0)
    source_count = int(replay.get("source_sample_count") or 0)
    completed_count = int(replay.get("completed_sample_count") or 0)
    exact_count = int(replay.get("exact_command_sample_count") or 0)
    clamped_count = int(replay.get("safety_clamped_sample_count") or 0)
    if (
        source_count != int(declared.get("source_sample_count") or -1)
        or completed_count != int(declared.get("completed_sample_count") or -1)
        or exact_count != int(declared.get("exact_command_sample_count") or -1)
        or clamped_count != int(declared.get("safety_clamped_sample_count") or -1)
    ):
        return []

    feeds = [
        {
            "id": "overhead-c922",
            "title": "Overhead C922",
            "camera": str(overhead.get("name") or "C922 overhead"),
            "kind": "physical_command_replay_observation",
            "role": "overhead_workspace",
            "url": media_url(verified_media["overhead_workspace"], repo_root),
            "window_start_seconds": 0,
            "window_end_seconds": overhead_end,
            "display_rotation_degrees": 180,
            "sha256": overhead.get("sha256"),
            "diagnostic_only": True,
            "metric_depth": False,
        },
        {
            "id": "wrist-d405",
            "title": "Wrist D405",
            "camera": str(wrist.get("name") or "D405 wrist"),
            "kind": "physical_command_replay_observation",
            "role": "wrist_gripper_upward",
            "url": media_url(wrist_browser, repo_root),
            "window_start_seconds": 0,
            "window_end_seconds": wrist_end,
            "display_rotation_degrees": 0,
            "sha256": wrist.get("sha256"),
            "browser_derivative_sha256": wrist_browser_digest,
            "diagnostic_only": True,
            "metric_depth": False,
        },
    ]
    return [
        {
            "id": (
                f"{CURRENT_MEASUREMENT_TASK}:"
                f"{capture.get('source_recording_id')}:dual-camera-replay"
            ),
            "task_id": CURRENT_MEASUREMENT_TASK,
            "title": "C2 → C1 dual-camera replay",
            "subtitle": (
                "Overhead + wrist evidence · board unchanged · "
                "approach timing and grasp retention unresolved"
            ),
            "sequence": 40_000,
            "status": "failed",
            "terminal_outcome": (
                "terminal_negative_board_unchanged_grasp_mechanism_unresolved"
            ),
            "proof_class": capture.get("proof_class"),
            "proof_label": "Physical replay observation · task unverified",
            "physical_authority": False,
            "frame_count": int(
                _as_mapping(overhead.get("observed")).get("frame_count") or 0
            ),
            "fps": float(overhead.get("fps") or 0),
            "duration_seconds": duration,
            "recorded_at": capture.get("completed_at"),
            "media": {
                "kind": "video",
                "url": feeds[0]["url"],
                "window_start_seconds": 0,
                "window_end_seconds": overhead_end,
                "display_rotation_degrees": 180,
            },
            "recording_feeds": feeds,
            "camera": "dual_camera_overhead_and_wrist",
            "metrics": [
                _metric("Replay samples", f"{completed_count}/{source_count}"),
                _metric("Exact command", exact_count),
                _metric("Safety-clamped", clamped_count, tone="warning"),
                _metric("Task verdict", "Unverified", tone="warning"),
            ],
            "notes": (
                "Both feeds cover the completed action replay. The wrist stream is "
                "display RGB only: no metric depth or camera-to-gripper calibration. "
                "No piece-sized endpoint change was detected, so this is a terminal "
                "negative diagnostic and not task success or training evidence."
            ),
            "phases": [{"name": "Physical command replay", "start": 0.0, "end": 1.0}],
            "case_id": "c2_to_c1_dual_camera_physical_replay",
            "source_recording_id": capture.get("source_recording_id"),
            "source_samples_sha256": capture.get("source_samples_sha256"),
            "evidence_receipt": {
                "path": capture_path.relative_to(repo_root).as_posix(),
                "sha256": capture_digest,
                "replay_receipt_sha256": capture.get("replay_receipt_sha256"),
            },
            "physical_task_success_verified": False,
            "training_admission": False,
            "promotion_authority": False,
            "missing_evidence": list(declared.get("unresolved_observables") or []),
        }
    ]


def _physical_canary_episodes(repo_root: Path) -> list[dict[str, Any]]:
    """Expose completed follower canaries as receipt-verified observations."""

    episodes: list[dict[str, Any]] = []
    root = repo_root / "runs" / "physical_excitation"
    if not root.resolve().is_relative_to(repo_root.resolve()):
        return []
    for receipt_path in sorted(root.glob("**/execution-*/execution_receipt.json")):
        receipt = _read_json(receipt_path)
        if (
            receipt.get("schema_version") != PHYSICAL_CANARY_RECEIPT_SCHEMA
            or receipt.get("status") != "completed_physical_canary"
            or receipt.get("physical_authority") is not False
            or receipt.get("physical_follower_torque_enabled") is not False
            or receipt.get("physical_motion_commanded") is not True
            or receipt.get("gateway_constructed") is not True
            or receipt.get("stop_before_further_robot_command") is not True
            or not _is_sha256(receipt.get("packet_sha256"))
            or not _is_sha256(receipt.get("action_sha256"))
        ):
            continue

        packet_path: Path | None = None
        packet: dict[str, Any] | None = None
        for candidate in sorted(receipt_path.parent.parent.glob("physical-canary-packet*.json")):
            value = _read_hash_bound_json(candidate, receipt.get("packet_sha256"))
            if (
                value is not None
                and value.get("schema_version") == PHYSICAL_CANARY_PACKET_SCHEMA
                and value.get("physical_authority") is False
                and value.get("physical_packet_execution_admitted") is True
                and value.get("simulation_contact_classification")
                == "diagnostic_sim_model_baseline_self_contact"
                and value.get("hardware_gate")
                == "no_new_or_worsened_kinematic_contact_plus_clear_workspace_and_bounded_normalization"
                and all(
                    _as_mapping(value.get("independent_review")).get(field) is True
                    for field in (
                        "frozen_action_reviewed",
                        "hardware_clear_workspace_acknowledged",
                        "hardware_readiness_acknowledged",
                        "diagnostic_sim_model_mismatch_acknowledged",
                    )
                )
            ):
                digest = hashlib.sha256(
                    json.dumps(
                        {key: item for key, item in value.items() if key != "plan_sha256"},
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                if digest == value.get("plan_sha256"):
                    packet_path, packet = candidate, value
                    break
        if packet_path is None or packet is None:
            continue

        payload = _as_mapping(packet.get("frozen_action_payload"))
        encoded = str(payload.get("base64") or "")
        try:
            raw_action_bytes = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            continue
        action_digest = hashlib.sha256(raw_action_bytes).hexdigest()
        shape = payload.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(isinstance(value, int) for value in shape)
            or shape[0] < 1
            or shape[1] != 6
            or action_digest != receipt.get("action_sha256")
            or action_digest != packet.get("action_sha256")
            or action_digest != payload.get("sha256")
            or action_digest != payload.get("simulation_consumer_sha256")
            or int(receipt.get("completed_samples") or 0) != shape[0]
        ):
            continue

        samples_path = Path(str(receipt.get("joint_samples_path") or ""))
        if not samples_path.is_absolute():
            samples_path = receipt_path.parent / samples_path
        samples_path = samples_path.resolve()
        if (
            not samples_path.is_file()
            or not samples_path.is_relative_to(receipt_path.parent.resolve())
            or not _is_sha256(receipt.get("joint_samples_sha256"))
        ):
            continue
        try:
            samples_digest = hashlib.sha256(samples_path.read_bytes()).hexdigest()
        except OSError:
            continue
        if samples_digest != receipt.get("joint_samples_sha256"):
            continue

        camera_finished = _as_mapping(receipt.get("camera_finished"))
        feeds: list[dict[str, Any]] = []
        valid_camera_evidence = True
        for role, title, fallback in (
            ("overhead", "Overhead C922", "overhead_c922.mp4"),
            ("wrist", "Wrist D405", "wrist_d405.browser.mp4"),
        ):
            report = _as_mapping(camera_finished.get(role))
            media_name = Path(str(report.get("browser_video_path") or fallback))
            media_path = (receipt_path.parent / "dual_camera" / media_name.name).resolve()
            try:
                media_digest = hashlib.sha256(media_path.read_bytes()).hexdigest()
            except OSError:
                valid_camera_evidence = False
                break
            if (
                media_name.name != str(report.get("browser_video_path") or fallback)
                or not media_path.is_relative_to((receipt_path.parent / "dual_camera").resolve())
                or report.get("status") != "completed"
                or report.get("diagnostic_only") is not True
                or report.get("metric_depth") is not False
                or media_digest != report.get("browser_video_sha256")
            ):
                valid_camera_evidence = False
                break
            feeds.append(
                {
                    "id": role,
                    "title": title,
                    "camera": str(report.get("camera_name") or title),
                    "kind": "physical_canary_observation",
                    "role": "overhead_workspace" if role == "overhead" else "wrist_gripper_upward",
                    "url": media_url(media_path, repo_root),
                    "window_start_seconds": float(report.get("action_start_video_offset_seconds") or 0),
                    "window_end_seconds": float(report.get("action_stop_video_offset_seconds") or 0),
                    "display_rotation_degrees": int(report.get("orientation_rotation_degrees") or 0),
                    "sha256": media_digest,
                    "diagnostic_only": True,
                    "metric_depth": False,
                }
            )
        if not valid_camera_evidence or len(feeds) != 2:
            continue

        execution_id = receipt_path.parent.name
        episodes.append(
            {
                "id": f"{PHYSICAL_CANARY_TASK}:{execution_id}",
                "task_id": PHYSICAL_CANARY_TASK,
                "title": "Follower-only physical canary",
                "subtitle": f"{int(receipt['completed_samples'])} exact follower samples · shoulder-pan probe · torque off",
                "sequence": 50_000,
                "status": "observed",
                "evaluator_verdict": None,
                "terminal_outcome": "physical_canary_completed_no_task_claim",
                "proof_class": "physical_canary_observation",
                "proof_label": _proof_label("physical_canary_observation"),
                "physical_authority": False,
                "frame_count": int(_as_mapping(camera_finished.get("overhead")).get("browser_frame_count") or 0),
                "fps": float(_as_mapping(camera_finished.get("overhead")).get("configured_fps") or 0),
                "duration_seconds": max((feed["window_end_seconds"] for feed in feeds), default=0),
                "recorded_at": receipt.get("completed_at") or _iso_timestamp(receipt_path),
                "media": {"kind": "video", "url": feeds[0]["url"], "display_rotation_degrees": feeds[0]["display_rotation_degrees"]},
                "recording_feeds": feeds,
                "camera": "dual_camera_overhead_and_wrist",
                "metrics": [
                    _metric("Exact samples", int(receipt["completed_samples"])),
                    _metric("Action hash", action_digest[:12]),
                    _metric("Observed pan excursion", receipt.get("observed_pan_excursion_degrees", "not reported"), unit="deg"),
                    _metric("Torque after close", "off", tone="good"),
                ],
                "notes": (
                    "Receipt-verified physical follower canary observation. Both camera feeds "
                    "are diagnostic-only; no P13 metric alignment, task consequence, or policy authority is claimed."
                ),
                "phases": [{"name": "Follower canary", "start": 0.0, "end": 1.0}],
                "case_id": "follower_only_physical_canary",
                "source_recording_id": execution_id,
                "action_array_sha256": action_digest,
                "evidence_receipt": {
                    "path": receipt_path.relative_to(repo_root).as_posix(),
                    "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                    "packet_path": packet_path.relative_to(repo_root).as_posix(),
                    "packet_sha256": receipt.get("packet_sha256"),
                    "joint_samples_sha256": receipt.get("joint_samples_sha256"),
                },
                "physical_task_success_verified": False,
                "training_admission": False,
                "promotion_authority": False,
                "missing_evidence": ["P13 metric camera/workcell alignment", "task consequence", "policy baseline"],
            }
        )
    return episodes


def _bidirectional_terminal_boundary_episodes(
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Admit the local Q13 contract-infeasibility package without task inflation."""

    receipt_path = (
        repo_root
        / "runs"
        / "bidirectional-pawn-push"
        / "20260727-terminal-evidence-v1"
        / "terminal_evidence_package.json"
    )
    receipt = _read_json(receipt_path)
    denominator = _as_mapping(receipt.get("denominator"))
    poster = _as_mapping(receipt.get("poster"))
    poster_path = repo_root / str(poster.get("path") or "")
    if not poster_path.resolve().is_relative_to(repo_root.resolve()):
        return []
    try:
        receipt_digest = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        poster_digest = hashlib.sha256(poster_path.read_bytes()).hexdigest()
    except OSError:
        return []
    if (
        receipt.get("schema_version")
        != "sim2claw.bidirectional_terminal_evidence_package.v1"
        or receipt.get("status")
        != "terminal_preregistered_contract_infeasibility_without_physical_attempt"
        or receipt.get("task_id") != BIDIRECTIONAL_TERMINAL_TASK
        or receipt.get("counted_action_hashes") != []
        or _as_mapping(denominator.get("real_to_sim"))
        != {"successful": 0, "attempted": 0}
        or _as_mapping(denominator.get("sim_to_real"))
        != {"successful": 0, "attempted": 0}
        or denominator.get("physical_attempts") != 0
        or poster_digest != poster.get("sha256")
    ):
        return []
    return [
        {
            "id": f"{BIDIRECTIONAL_TERMINAL_TASK}:q06-scene-gate",
            "task_id": BIDIRECTIONAL_TERMINAL_TASK,
            "title": "Bidirectional pawn push contract stop",
            "subtitle": (
                "10/10 preregistered lanes rejected before compilation · "
                "0 physical attempts"
            ),
            "sequence": 60_000,
            "status": "blocked",
            "terminal_outcome": "no_admissible_case_before_action_compilation",
            "proof_class": receipt.get("proof_class"),
            "proof_label": "Frozen contract infeasibility · no task result",
            "physical_authority": False,
            "frame_count": 1,
            "fps": 0,
            "duration_seconds": 0,
            "recorded_at": _iso_timestamp(receipt_path),
            "media": {"kind": "image", "url": media_url(poster_path, repo_root)},
            "recording_feeds": [],
            "camera": "C922 + D405 color + Pi IMX708 RGB",
            "metrics": [
                _metric("REAL→SIM", "0/0", tone="warning"),
                _metric("SIM→REAL", "0/0", tone="warning"),
                _metric("Rejected lanes", "10/10", tone="warning"),
                _metric("Physical attempts", 0),
            ],
            "notes": str(receipt.get("claim_boundary") or ""),
            "phases": [{"name": "Motion-free scene gate", "start": 0.0, "end": 1.0}],
            "case_id": "q06_all_cases_exclusion_rejected",
            "action_array_sha256": None,
            "evidence_receipt": {
                "path": receipt_path.relative_to(repo_root).as_posix(),
                "sha256": receipt_digest,
            },
            "physical_task_success_verified": False,
            "simulator_task_success_verified": False,
            "bidirectional_transfer_verified": False,
            "training_admission": False,
            "promotion_authority": False,
        }
    ]


def _hil_identifiability_episodes(repo_root: Path) -> list[dict[str, Any]]:
    """Project only the four receipt-verified HIL packets into Replay."""

    try:
        bundle = verify_hil_publication(repo_root=repo_root)
    except (OSError, ValueError):
        return []
    publication = _as_mapping(bundle.get("publication"))
    evidence_receipt = _as_mapping(bundle.get("evidence_receipt"))
    titles = {
        "HIL-GRIPPER-05": "HIL · empty gripper close / open",
        "HIL-SHOULDER-LIFT-22": "HIL · shoulder-lift response",
        "HIL-ELBOW-FLEX-22": "HIL · elbow-flex response",
        "HIL-WRIST-FLEX-30": "HIL · wrist-flex response",
    }
    subtitles = {
        "HIL-GRIPPER-05": "Admitted unloaded response · overhead + wrist",
        "HIL-SHOULDER-LIFT-22": (
            "Admitted physical span · simulator candidate rejected"
        ),
        "HIL-ELBOW-FLEX-22": "Rejected · stall evidence observed",
        "HIL-WRIST-FLEX-30": "Rejected · wrist-camera coverage incomplete",
    }
    episodes: list[dict[str, Any]] = []
    for sequence, packet in enumerate(bundle.get("packets") or [], start=41_000):
        if not isinstance(packet, dict):
            return []
        packet_id = str(packet.get("packet_id") or "")
        raw = _as_mapping(packet.get("raw"))
        evaluation = _as_mapping(packet.get("evaluation"))
        summary = _as_mapping(packet.get("summary"))
        session = (repo_root / str(packet.get("session_relative") or "")).resolve()
        if not session.is_relative_to(repo_root.resolve()):
            return []
        artifact_sha = _as_mapping(raw.get("artifact_sha256"))
        cameras = _as_mapping(summary.get("cameras"))
        overhead_metrics = _as_mapping(cameras.get("overhead"))
        wrist_metrics = _as_mapping(cameras.get("wrist"))
        overhead_path = session / "overhead_c922.mp4"
        overhead_sha = artifact_sha.get("overhead_c922.mp4")
        if (
            overhead_metrics.get("status") != "completed"
            or not overhead_path.is_file()
            or sha256_file(overhead_path) != overhead_sha
        ):
            return []
        overhead_duration = float(overhead_metrics.get("duration_seconds") or 0)
        overhead_frames = int(overhead_metrics.get("frames") or 0)
        feeds = [
            {
                "id": f"{packet_id.lower()}-overhead-c922",
                "title": "Overhead C922",
                "camera": "C922 Pro Stream Webcam",
                "kind": "physical_hil_observation",
                "role": "overhead_workspace",
                "url": media_url(overhead_path, repo_root),
                "window_start_seconds": 0,
                "window_end_seconds": overhead_duration,
                "display_rotation_degrees": 180,
                "sha256": overhead_sha,
                "diagnostic_only": True,
                "metric_depth": False,
            }
        ]
        wrist_browser = session / "wrist_d405.browser.mp4"
        wrist_browser_sha = artifact_sha.get("wrist_d405.browser.mp4")
        if (
            wrist_metrics.get("status") == "completed"
            and wrist_browser_sha
            and wrist_browser.is_file()
            and sha256_file(wrist_browser) == wrist_browser_sha
        ):
            feeds.append(
                {
                    "id": f"{packet_id.lower()}-wrist-d405",
                    "title": "Wrist D405",
                    "camera": "Intel RealSense D405 · display RGB only",
                    "kind": "physical_hil_observation",
                    "role": "wrist_gripper_upward",
                    "url": media_url(wrist_browser, repo_root),
                    "window_start_seconds": 0,
                    "window_end_seconds": float(
                        wrist_metrics.get("duration_seconds") or 0
                    ),
                    "display_rotation_degrees": 0,
                    "sha256": artifact_sha.get("wrist_d405.mkv"),
                    "browser_derivative_sha256": wrist_browser_sha,
                    "diagnostic_only": True,
                    "metric_depth": False,
                }
            )
        lag = _as_mapping(
            _as_mapping(summary.get("tracking")).get(
                "requested_to_actual_best_lag"
            )
        )
        current = _as_mapping(summary.get("current_raw"))
        failures = [str(value) for value in evaluation.get("failures") or []]
        admitted = evaluation.get("admitted") is True
        episodes.append(
            {
                "id": f"{CURRENT_MEASUREMENT_TASK}:{packet_id}:hil",
                "task_id": CURRENT_MEASUREMENT_TASK,
                "title": titles.get(packet_id, packet_id),
                "subtitle": subtitles.get(packet_id, "Bounded physical HIL packet"),
                "sequence": sequence,
                "status": "passed" if admitted else "failed",
                "terminal_outcome": str(evaluation.get("verdict") or "reject_packet"),
                "proof_class": "physical_hil_unloaded_joint_observation",
                "proof_label": (
                    "Physical HIL · unloaded measurement admitted"
                    if admitted
                    else "Physical HIL · evaluator rejected"
                ),
                "physical_authority": False,
                "physical_task_success_verified": False,
                "training_admission": False,
                "promotion_authority": False,
                "frame_count": overhead_frames,
                "fps": (
                    overhead_frames / overhead_duration
                    if overhead_duration > 0
                    else 0
                ),
                "duration_seconds": float(summary.get("duration_seconds") or 0),
                "recorded_at": raw.get("created_at"),
                "media": {
                    "kind": "video",
                    "url": feeds[0]["url"],
                    "window_start_seconds": 0,
                    "window_end_seconds": overhead_duration,
                    "display_rotation_degrees": 180,
                },
                "recording_feeds": feeds,
                "camera": (
                    "dual_camera_overhead_and_wrist"
                    if len(feeds) == 2
                    else "overhead_only_wrist_evidence_unavailable"
                ),
                "metrics": [
                    _metric(
                        "Actual span",
                        round(float(summary.get("actual_span_degrees") or 0), 2),
                        unit="deg",
                        tone="good" if admitted else "warning",
                    ),
                    _metric(
                        "Best lag",
                        round(float(lag.get("lag_seconds") or 0), 3),
                        unit="s",
                    ),
                    _metric(
                        "Lag-aligned RMSE",
                        round(float(lag.get("lag_aligned_rmse") or 0), 3),
                        unit="deg",
                        tone="good" if admitted else "warning",
                    ),
                    _metric(
                        "Current p95",
                        current.get("p95_absolute"),
                        unit="raw register",
                        tone="warning" if failures else "neutral",
                    ),
                ],
                "notes": (
                    "This packet is an unloaded joint-response observation. It does "
                    "not prove contact, pawn-task success, physical transfer, or "
                    "training suitability. "
                    + (
                        "Evaluator admitted the bounded measurement."
                        if admitted
                        else "Evaluator rejected it: " + ", ".join(failures) + "."
                    )
                ),
                "phases": [
                    {"name": "Preregistered HIL action", "start": 0.0, "end": 1.0}
                ],
                "case_id": "bounded_hil_identifiability_packet",
                "source_recording_id": packet_id,
                "action_array_sha256": raw.get("action_tensor_sha256"),
                "evidence_receipt": {
                    "path": (
                        str(
                            _as_mapping(publication.get("physical")).get(
                                "evidence_root"
                            )
                        )
                        + "/receipt.json"
                    ),
                    "sha256": _as_mapping(publication.get("physical")).get(
                        "receipt_sha256"
                    ),
                    "embedded_digest": evidence_receipt.get("receipt_digest"),
                    "packet_evaluation_sha256": _as_mapping(packet.get("event")).get(
                        "evaluation_sha256"
                    ),
                },
                "missing_evidence": failures
                + [
                    "contact_state",
                    "strict_task_consequence",
                    "calibrated_force_or_current",
                ],
            }
        )
    return episodes


def _verified_tracked_publication_replay(
    row: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any] | None:
    """Verify the tracked receipt, trace, recording, and action binding."""

    evidence_receipt = row.get("evidence_receipt")
    binding_sources = row.get("_binding_sources")
    recording_id = str(row.get("source_recording_id") or "")
    action_sha256 = str(row.get("action_array_sha256") or "")
    state_trace_sha256 = str(row.get("state_trace_sha256") or "")
    if (
        row.get("gallery_source") != "tracked_publication_bundle"
        or not recording_id
        or not _is_sha256(action_sha256)
        or not _is_sha256(state_trace_sha256)
        or not isinstance(evidence_receipt, dict)
        or not isinstance(binding_sources, dict)
        or evidence_receipt.get("path")
        != binding_sources.get("evidence_receipt_path")
        or not _is_sha256(evidence_receipt.get("sha256"))
    ):
        return None

    receipt_path = _bound_file(
        repo_root,
        binding_sources.get("evidence_receipt_path"),
        RANKED_GRASP_OUTPUT_ROOT,
    )
    trace_path = _bound_file(
        repo_root,
        binding_sources.get("state_trace_path"),
        RANKED_GRASP_PUBLICATION_ROOT,
    )
    if receipt_path is None or trace_path is None:
        return None

    receipt = _read_hash_bound_json(receipt_path, evidence_receipt.get("sha256"))
    trace = _read_hash_bound_json(trace_path, state_trace_sha256)
    if receipt is None or trace is None:
        return None
    receipt_episode = receipt.get("episode")
    if (
        receipt.get("schema_version")
        != "sim2claw.pawn_bg_grasp_episode_probe.v1"
        or not isinstance(receipt_episode, dict)
        or receipt_episode.get("recording_id") != recording_id
        or receipt_episode.get("action_array_sha256") != action_sha256
        or receipt_episode.get("action_byte_identical") is not True
        or trace.get("schema_version") != "sim2claw.mujoco_body_state_trace.v1"
    ):
        return None

    verified = dict(row)
    verified.pop("_binding_sources", None)
    return verified


def _teleop_episodes(repo_root: Path) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    ranked_by_recording: dict[str, dict[str, Any]] = {}
    duplicate_recordings: set[str] = set()
    for row in _ranked_grasp_episodes(
        repo_root,
        _include_generated_alternates=False,
        _include_binding_sources=True,
    ):
        verified = _verified_tracked_publication_replay(row, repo_root)
        if verified is None:
            continue
        recording_id = str(verified["source_recording_id"])
        if recording_id in ranked_by_recording:
            duplicate_recordings.add(recording_id)
            continue
        ranked_by_recording[recording_id] = verified
    for recording_id in duplicate_recordings:
        ranked_by_recording.pop(recording_id, None)
    receipt_paths = sorted(
        [
            *(
                repo_root / "datasets" / "manipulation_source_recordings"
            ).glob("*/recording_receipt.json"),
            # Historical ACT-named raw recordings remain inspectable evidence.
            *(repo_root / "datasets" / "act_source_recordings").glob(
                "*/recording_receipt.json"
            ),
        ]
    )
    for sequence, receipt_path in enumerate(receipt_paths):
        receipt = _read_json(receipt_path)
        mode = str(receipt.get("mode") or "")
        if mode not in {"simulation_follower", "physical_follower"}:
            continue
        recording_id = str(receipt.get("recording_id") or sequence)
        ranked_replay = ranked_by_recording.get(recording_id)
        replay_receipt: dict[str, Any] = {}
        phase_a_comparison: dict[str, Any] = {}
        if mode == "physical_follower":
            replay_receipt, inspection = _verified_physical_sim_replay(
                receipt_path,
                receipt,
                recording_id,
                repo_root,
            )
            phase_a_comparison = _verified_phase_a_comparison(
                receipt_path,
                receipt,
                recording_id,
            )
            if not replay_receipt:
                inspection = (
                    dict(ranked_replay["inspection"])
                    if ranked_replay and ranked_replay.get("inspection")
                    else None
                )
        else:
            trace_path = receipt_path.parent / str(
                receipt.get("state_trace_path") or "state_trace.json"
            )
            inspection = (
                _inspection(trace_path, repo_root) if trace_path.is_file() else None
            )
        if mode == "simulation_follower" and inspection is None:
            continue
        source_proof_class = str(
            receipt.get("proof_class") or "simulation_teleoperation_source"
        )
        proof_class = (
            "physical_source_simulation_command_replay"
            if mode == "physical_follower"
            else source_proof_class
        )
        outcome = str(receipt.get("outcome_label") or "recorded")
        video_receipt = (
            receipt.get("overhead_video")
            if isinstance(receipt.get("overhead_video"), dict)
            else {}
        )
        wrist_video_receipt = (
            receipt.get("wrist_video")
            if isinstance(receipt.get("wrist_video"), dict)
            else {}
        )
        video_start = float(
            video_receipt.get("action_start_video_offset_seconds")
            or video_receipt.get("teleoperation_start_video_offset_seconds")
            or 0
        )
        video_end = float(
            video_receipt.get("action_stop_video_offset_seconds")
            or video_receipt.get("teleoperation_stop_video_offset_seconds")
            or 0
        )
        duration = float(receipt.get("duration_seconds") or 0)
        if video_end > video_start:
            duration = video_end - video_start
        overhead_source_path = receipt_path.parent / str(
            video_receipt.get("video_path") or "overhead_c922.mp4"
        )
        video_path = receipt_path.parent / str(
            video_receipt.get("browser_video_path")
            or video_receipt.get("video_path")
            or "overhead_c922.mp4"
        )
        wrist_browser_path = receipt_path.parent / str(
            wrist_video_receipt.get("browser_video_path")
            or "wrist_d405.browser.mp4"
        )
        wrist_source_path = receipt_path.parent / str(
            wrist_video_receipt.get("video_path") or "wrist_d405.mkv"
        )
        wrist_hashes_valid = (
            wrist_browser_path.is_file()
            and wrist_source_path.is_file()
            and _is_sha256(wrist_video_receipt.get("browser_video_sha256"))
            and _is_sha256(wrist_video_receipt.get("video_sha256"))
            and hashlib.sha256(wrist_browser_path.read_bytes()).hexdigest()
            == wrist_video_receipt.get("browser_video_sha256")
            and hashlib.sha256(wrist_source_path.read_bytes()).hexdigest()
            == wrist_video_receipt.get("video_sha256")
        )
        overhead_source_hash = video_receipt.get("video_sha256")
        overhead_source_hash_valid = overhead_source_path.is_file() and (
            (
                _is_sha256(overhead_source_hash)
                and hashlib.sha256(overhead_source_path.read_bytes()).hexdigest()
                == overhead_source_hash
            )
            or overhead_source_hash is None
        )
        overhead_browser_hash = video_receipt.get("browser_video_sha256")
        overhead_hashes_valid = overhead_source_hash_valid and video_path.is_file() and (
            (
                _is_sha256(overhead_browser_hash)
                and hashlib.sha256(video_path.read_bytes()).hexdigest()
                == overhead_browser_hash
            )
            or (
                video_path == overhead_source_path
                and overhead_browser_hash in {None, overhead_source_hash}
            )
        )
        recording_feeds: list[dict[str, Any]] = []
        if overhead_hashes_valid:
            recording_feeds.append(
                {
                    "id": "overhead-c922",
                    "title": "Overhead C922",
                    "camera": str(
                        video_receipt.get("camera_name") or "C922 overhead"
                    ),
                    "kind": "physical_teleoperation_source_observation",
                    "role": "overhead_workspace",
                    "url": media_url(video_path, repo_root),
                    "window_start_seconds": video_start,
                    "window_end_seconds": video_end,
                    "display_rotation_degrees": int(
                        video_receipt.get("orientation_rotation_degrees") or 0
                    ),
                    "sha256": video_receipt.get("video_sha256"),
                    "browser_derivative_sha256": video_receipt.get(
                        "browser_video_sha256"
                    ),
                    "diagnostic_only": True,
                    "metric_depth": False,
                }
            )
        if wrist_hashes_valid:
            wrist_start = float(
                wrist_video_receipt.get("action_start_video_offset_seconds")
                or wrist_video_receipt.get(
                    "teleoperation_start_video_offset_seconds"
                )
                or 0
            )
            wrist_end = float(
                wrist_video_receipt.get("action_stop_video_offset_seconds")
                or wrist_video_receipt.get(
                    "teleoperation_stop_video_offset_seconds"
                )
                or 0
            )
            recording_feeds.append(
                {
                    "id": "wrist-d405",
                    "title": "Wrist D405",
                    "camera": str(
                        wrist_video_receipt.get("camera_name") or "D405 wrist"
                    ),
                    "kind": "physical_teleoperation_source_observation",
                    "role": "wrist_gripper_upward",
                    "url": media_url(wrist_browser_path, repo_root),
                    "window_start_seconds": wrist_start,
                    "window_end_seconds": wrist_end,
                    "display_rotation_degrees": int(
                        wrist_video_receipt.get("orientation_rotation_degrees")
                        or 0
                    ),
                    "sha256": wrist_video_receipt.get("video_sha256"),
                    "browser_derivative_sha256": wrist_video_receipt.get(
                        "browser_video_sha256"
                    ),
                    "diagnostic_only": True,
                    "metric_depth": False,
                }
            )
        if phase_a_comparison:
            phase_outputs = _as_mapping(phase_a_comparison.get("outputs"))
            comparison_video_path = receipt_path.parent / str(
                phase_outputs["comparison_video_path"]
            )
            comparison_duration = float(
                phase_a_comparison.get("timing_and_frame_lineage", {}).get(
                    "output_frame_count", 0
                )
            ) / max(
                1.0,
                float(
                    phase_a_comparison.get(
                        "timing_and_frame_lineage", {}
                    ).get("output_fps", 0)
                ),
            )
            recording_feeds.insert(
                0,
                {
                    "id": "phase-a-comparison",
                    "title": "Phase A proof",
                    "camera": "C922 + observed-joint MuJoCo",
                    "kind": "real_to_sim_comparison",
                    "role": "reviewer_visible_three_lane_comparison",
                    "url": media_url(comparison_video_path, repo_root),
                    "window_start_seconds": 0.0,
                    "window_end_seconds": comparison_duration,
                    "display_rotation_degrees": 0,
                    "sha256": phase_outputs[
                        "comparison_video_sha256"
                    ],
                    "diagnostic_only": True,
                    "metric_depth": False,
                },
            )
        media = (
            {
                "kind": "video",
                "url": media_url(video_path, repo_root),
                "window_start_seconds": video_start,
                "window_end_seconds": video_end,
                "display_rotation_degrees": int(
                    video_receipt.get("orientation_rotation_degrees") or 0
                ),
            }
            if overhead_hashes_valid
            else {"kind": "none"}
        )
        if phase_a_comparison:
            phase_outputs = _as_mapping(phase_a_comparison.get("outputs"))
            comparison_video_path = receipt_path.parent / str(
                phase_outputs["comparison_video_path"]
            )
            media = {
                "kind": "video",
                "url": media_url(comparison_video_path, repo_root),
                "window_start_seconds": 0.0,
                "window_end_seconds": recording_feeds[0][
                    "window_end_seconds"
                ],
                "display_rotation_degrees": 0,
            }
        metrics = [
            _metric("Samples", receipt.get("sample_count", "—")),
            _metric("Rate", receipt.get("sample_hz", "—"), unit="Hz"),
            _metric("Outcome", _title(outcome)),
        ]
        if replay_receipt:
            metrics.extend(
                [
                    _metric(
                        "Sim body RMSE",
                        round(
                            float(
                                replay_receipt.get(
                                    "aggregate_body_joint_rmse_degrees", 0
                                )
                            ),
                            2,
                        ),
                        unit="deg",
                    ),
                    _metric(
                        "Worst sim error",
                        round(
                            float(
                                replay_receipt.get(
                                    "maximum_body_joint_error_degrees", 0
                                )
                            ),
                            2,
                        ),
                        unit="deg",
                    ),
                ]
            )
        if phase_a_comparison:
            phase_evaluator = _as_mapping(
                phase_a_comparison.get("evaluator")
            )
            metrics.extend(
                [
                    _metric("REAL → SIM", "Partial", tone="warning"),
                    _metric(
                        "Physics gate",
                        "Blocked"
                        if phase_evaluator.get(
                            "exact_action_replay_eligible"
                        )
                        is False
                        else "Eligible",
                        tone="warning",
                    ),
                ]
            )
        action_sha256 = str(
            (
                replay_receipt.get("action_array_sha256")
                if replay_receipt
                else (ranked_replay or {}).get("action_array_sha256")
            )
            or ""
        )
        source_samples_sha256 = str(
            replay_receipt.get("source_samples_sha256") or ""
        )
        replay_binding_sha256 = action_sha256 or source_samples_sha256
        physics_available = inspection is not None and _is_sha256(replay_binding_sha256)
        if not physics_available:
            inspection = None
            action_sha256 = ""
            source_samples_sha256 = ""
        source_square = str(receipt.get("source_square") or "—")
        destination_square = str(
            receipt.get("destination_square")
            or receipt.get("target_square_operator_metadata")
            or "—"
        )
        is_physical_library = (
            mode == "physical_follower"
            and receipt_path.is_relative_to(
                repo_root / "datasets" / "manipulation_source_recordings"
            )
        )
        if is_physical_library:
            for metric in metrics:
                if metric.get("label") == "Outcome":
                    metric["label"] = "Operator label"
                    break
        task_id = (
            PHYSICAL_EPISODE_LIBRARY_TASK
            if is_physical_library
            else str(receipt.get("task_id") or "manipulation_source_recordings")
        )
        comparison = None
        if is_physical_library and media.get("kind") == "video":
            comparison = {
                "schema_version": COMPARISON_SCHEMA_VERSION,
                "timeline_alignment": "normalized_recorded_action_window",
                "real": {
                    "available": True,
                    "proof_class": source_proof_class,
                    "camera": "C922 overhead",
                    "source_pixels": True,
                },
                "visual_twin": {
                    "available": False,
                    "kind": "unavailable",
                    "camera_alignment": "not_measured",
                    "source_pixels": False,
                    "physics_authority": "none",
                    "proof_class": "unavailable",
                    "notice": (
                        "No image-derived visual twin is admitted. The retired "
                        "pixel filter was not simulation evidence."
                    ),
                },
                "simulator_twin": {
                    "available": physics_available,
                    "kind": (
                        "mujoco_source_command_reconstruction"
                        if physics_available
                        else "missing"
                    ),
                    "camera_alignment": "calibrated_workcell_view",
                    "source_pixels": False,
                    "physics_authority": "mujoco" if physics_available else "none",
                    "proof_class": (
                        "simulation_physical_command_replay_diagnostic"
                        if replay_receipt and physics_available
                        else "retained_action_frozen_simulation_replay"
                        if physics_available
                        else "unavailable"
                    ),
                    "action_array_sha256": action_sha256 or None,
                    "source_samples_sha256": source_samples_sha256 or None,
                    "action_byte_identical": (
                        True
                        if physics_available and not replay_receipt
                        else False
                        if physics_available
                        else None
                    ),
                    "command_transform": (
                        "declared_unit_conversion_and_model_bound_clipping"
                        if replay_receipt and physics_available
                        else "byte_identical_action_array"
                        if physics_available
                        else None
                    ),
                    "notice": (
                        (
                            "Camera-matched MuJoCo reconstruction driven by the "
                            "recorded source commands. The replay declares unit "
                            "conversion and model-bound clipping; it is diagnostic "
                            "simulation, not byte-identical action or task evidence."
                        )
                        if replay_receipt and physics_available
                        else (
                            "Camera-matched MuJoCo reconstruction bound to a "
                            "retained byte-identical action trace."
                        )
                        if physics_available
                        else (
                            "No receipt-bound simulator reconstruction is available."
                        )
                    ),
                },
                "physics_replay": {
                    "available": physics_available,
                    "kind": "mujoco_action_frozen_state_trace"
                    if physics_available
                    else "missing",
                    "proof_class": (
                        "simulation_physical_command_replay_diagnostic"
                        if replay_receipt and physics_available
                        else "retained_action_frozen_simulation_replay"
                        if physics_available
                        else "unavailable"
                    ),
                    "action_array_sha256": action_sha256 or None,
                    "source_samples_sha256": source_samples_sha256 or None,
                    "action_byte_identical": (
                        True
                        if physics_available and not replay_receipt
                        else False
                        if physics_available
                        else None
                    ),
                    "command_transform": (
                        "declared_unit_conversion_and_model_bound_clipping"
                        if replay_receipt and physics_available
                        else "byte_identical_action_array"
                        if physics_available
                        else None
                    ),
                    "binding": (
                        {
                            "kind": (
                                "source_samples_bound_sim_replay_receipt"
                                if replay_receipt
                                else "tracked_publication_recording_and_action"
                            ),
                            "recording_id": recording_id,
                            "action_array_sha256": action_sha256 or None,
                            "source_samples_sha256": source_samples_sha256 or None,
                            "evidence_receipt": (
                                {
                                    "path": (
                                        str(
                                            (
                                                receipt_path.parent
                                                / "sim_replay_receipt.json"
                                            ).relative_to(repo_root)
                                        )
                                    ),
                                    "sha256": hashlib.sha256(
                                        (
                                            receipt_path.parent
                                            / "sim_replay_receipt.json"
                                        ).read_bytes()
                                    ).hexdigest(),
                                }
                                if replay_receipt
                                else (ranked_replay or {}).get("evidence_receipt")
                            ),
                            "state_trace_sha256": (
                                replay_receipt.get("state_trace_sha256")
                                if replay_receipt
                                else (ranked_replay or {}).get(
                                    "state_trace_sha256"
                                )
                            ),
                        }
                        if physics_available
                        else None
                    ),
                    "notice": (
                        (
                            "A local receipt binds this recording ID and immutable "
                            "source samples to the MuJoCo state trace. Source commands "
                            "undergo declared unit conversion and model-bound clipping; "
                            "this is not byte-identical action evidence."
                        )
                        if replay_receipt and physics_available
                        else (
                            "A tracked receipt binds this recording ID to the "
                            "byte-identical action array and retained MuJoCo state trace."
                        )
                        if physics_available
                        else (
                            "No receipt-bound MuJoCo state trace is "
                            "available for this physical recording. Studio does "
                            "not synthesize one."
                        )
                    ),
                },
            }
            if phase_a_comparison:
                phase_visual = _as_mapping(
                    phase_a_comparison.get("visual_twin")
                )
                phase_physics = _as_mapping(
                    phase_a_comparison.get("physics_replay")
                )
                phase_outputs = _as_mapping(
                    phase_a_comparison.get("outputs")
                )
                comparison = {
                    "schema_version": COMPARISON_SCHEMA_VERSION,
                    "timeline_alignment": (
                        "source_sample_index_with_original_camera_timestamp_lookup"
                    ),
                    "composite_video": {
                        "available": True,
                        "kind": "mobile_vertical_three_lane_mp4",
                        "sha256": phase_outputs[
                            "comparison_video_sha256"
                        ],
                    },
                    "real": {
                        "available": True,
                        "proof_class": source_proof_class,
                        "camera": "C922 overhead",
                        "source_pixels": True,
                    },
                    "visual_twin": {
                        "available": True,
                        "kind": "observed_joint_kinematic_reconstruction",
                        "camera_alignment": (
                            "current_conditional_c922_visual_only"
                        ),
                        "source_pixels": False,
                        "physics_authority": "none",
                        "proof_class": phase_visual.get(
                            "proof_class"
                        ),
                        "state_trace_sha256": phase_visual.get(
                            "state_trace_sha256"
                        ),
                        "notice": phase_visual.get(
                            "piece_motion_authority"
                        ),
                    },
                    "simulator_twin": {
                        "available": False,
                        "kind": "fail_closed",
                        "camera_alignment": (
                            "current_conditional_c922_visual_only"
                        ),
                        "source_pixels": False,
                        "physics_authority": "none",
                        "proof_class": "unavailable",
                        "action_array_sha256": None,
                        "source_samples_sha256": receipt.get(
                            "samples_sha256"
                        ),
                        "action_byte_identical": False,
                        "command_transform": None,
                        "notice": "; ".join(
                            str(value)
                            for value in phase_physics.get(
                                "blockers", []
                            )
                        ),
                    },
                    "physics_replay": {
                        "available": False,
                        "kind": "fail_closed",
                        "proof_class": "unavailable",
                        "action_array_sha256": None,
                        "source_samples_sha256": receipt.get(
                            "samples_sha256"
                        ),
                        "action_byte_identical": False,
                        "command_transform": None,
                        "binding": {
                            "kind": "phase_a_fail_closed_receipt",
                            "recording_id": recording_id,
                            "evidence_receipt": {
                                "path": str(
                                    (
                                        receipt_path.parent
                                        / PHASE_A_COMPARISON_RECEIPT
                                    ).relative_to(repo_root)
                                ),
                                "sha256": sha256_file(
                                    receipt_path.parent
                                    / PHASE_A_COMPARISON_RECEIPT
                                ),
                            },
                        },
                        "notice": (
                            "Physics was not executed. The third lane shows "
                            "the receipt-owned blockers instead of substituting "
                            "a visual reconstruction."
                        ),
                    },
                }
        episodes.append(
            {
                "id": f"{task_id}:{recording_id}",
                "task_id": task_id,
                "title": (
                    "Phase A · D1 → D2 REAL → SIM"
                    if phase_a_comparison
                    else "Physical episode"
                    if is_physical_library
                    else str(
                        receipt.get("label") or f"Teleop recording {sequence + 1}"
                    )
                ),
                "subtitle": (
                    (
                        "Visually verified D1 → D2 · raw receipt still says "
                        f"{source_square.upper()} → {destination_square.upper()} · "
                        "observed-joint twin available · physics fail-closed"
                    )
                    if phase_a_comparison
                    else (
                        f"{_title(str(receipt.get('piece_id', 'piece')))} · "
                        f"{source_square.upper()} → {destination_square.upper()} · "
                        f"{'simulator replay paired' if physics_available else 'simulator trace missing'}"
                    )
                ),
                "sequence": 30_000 + sequence,
                "status": (
                    "recorded"
                    if is_physical_library
                    else
                    "passed"
                    if outcome == "success"
                    else "failed"
                    if outcome == "failure"
                    else "recorded"
                ),
                "terminal_outcome": (
                    (
                        "phase_a_visual_artifact_passed_physics_ineligible_fail_closed"
                    )
                    if phase_a_comparison
                    else f"operator_label_{outcome}_unqualified"
                    if is_physical_library
                    else outcome
                ),
                "proof_class": (
                    source_proof_class if is_physical_library else proof_class
                ),
                "source_proof_class": source_proof_class,
                "proof_label": (
                    "Physical source · recorded, not admitted"
                    if is_physical_library
                    else _proof_label(proof_class)
                ),
                "physical_authority": False,
                "frame_count": (
                    inspection["frame_count"]
                    if inspection is not None
                    else receipt.get("sample_count")
                ),
                "fps": (
                    inspection["fps"]
                    if inspection is not None
                    else receipt.get("sample_hz")
                ),
                "duration_seconds": (
                    duration
                    or (
                        inspection["duration_seconds"]
                        if inspection is not None
                        else 0
                    )
                ),
                "recorded_at": _iso_timestamp(receipt_path),
                "media": media,
                "recording_feeds": (
                    recording_feeds if is_physical_library else []
                ),
                "camera": (
                    "C922 overhead + D405 wrist"
                    if is_physical_library and wrist_hashes_valid
                    else "C922 overhead"
                    if is_physical_library
                    else "free_orbit"
                ),
                "metrics": metrics,
                "notes": (
                    (
                        f"{str(receipt.get('notes') or '').strip()} "
                        "The physical recording and source-command MuJoCo replay "
                        "remain separate proof classes."
                    ).strip()
                    if is_physical_library
                    else str(receipt.get("notes") or "").strip()
                ),
                "phases": [{"name": "Teleoperation", "start": 0.0, "end": 1.0}],
                "case_id": (
                    f"{source_square.lower()}_to_{destination_square.lower()}_physical"
                    if is_physical_library
                    else "simulation_teleoperation_source"
                ),
                "source_recording_id": recording_id,
                "action_array_sha256": action_sha256 or None,
                "comparison": comparison,
            }
        )
        if inspection is not None:
            episodes[-1]["inspection"] = inspection
    return episodes


def _pid_exists(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def _registered_processes(repo_root: Path) -> list[dict[str, Any]]:
    root = repo_root / "runs" / "studio" / "processes"
    processes: list[dict[str, Any]] = []
    if not root.exists():
        return processes
    paths = sorted(
        root.glob("*.json"),
        key=lambda value: value.stat().st_mtime,
        reverse=True,
    )[:30]
    for path in paths:
        row = _read_json(path)
        if not row:
            continue
        if row.get("status") == "running" and not _pid_exists(row.get("pid")):
            row["status"] = "interrupted"
            row["phase"] = "Process ended without a final heartbeat"
        row["source"] = "heartbeat"
        row["physical_authority"] = False
        processes.append(row)
    return processes


def _groot_export_progress(repo_root: Path, command: str) -> dict[str, Any]:
    try:
        tokens = shlex.split(command)
        command_index = tokens.index("groot-export")
    except (ValueError, IndexError):
        return {}
    output = repo_root / "datasets" / "chess_pick_place_groot_v1"
    maximum: int | None = None
    index = command_index + 1
    while index < len(tokens):
        token = tokens[index]
        if token == "--output" and index + 1 < len(tokens):
            output = Path(tokens[index + 1]).expanduser()
            index += 1
        elif token.startswith("--output="):
            output = Path(token.split("=", 1)[1]).expanduser()
        elif token == "--max-episodes" and index + 1 < len(tokens):
            maximum = int(tokens[index + 1])
            index += 1
        elif token.startswith("--max-episodes="):
            maximum = int(token.split("=", 1)[1])
        index += 1
    if not output.is_absolute():
        output = repo_root / output
    contract = _read_json(repo_root / "configs" / "tasks" / "chess_pick_place_groot_v1.json")
    expected = len(contract.get("training_episodes", []))
    if maximum is not None:
        expected = min(expected, maximum) if expected else maximum
    current = len(list(output.glob("videos/**/episode_*.mp4"))) if output.exists() else 0
    if expected <= 0:
        return {}
    return {
        "current": current,
        "total": expected,
        "progress": min(1.0, current / expected),
        "phase": f"Generating demonstration {min(current + 1, expected)} of {expected}",
    }


def _system_processes(
    repo_root: Path,
    registered: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    try:
        output = subprocess.run(
            ["ps", "-axo", "pid=,etime=,command="],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    registered_rows = list(registered)
    known = {int(row.get("pid", -1)) for row in registered_rows}
    known_activity_keys = {
        (str(row.get("task_id")), str(row.get("kind")))
        for row in registered_rows
        if row.get("status") == "running"
    }
    command_markers = (
        "sim2claw act-train",
        "sim2claw act-eval",
        "sim2claw groot-export",
        "sim2claw groot-expert-eval",
        "sim2claw grasp-probe",
    )
    rows: list[dict[str, Any]] = []
    for line in output.splitlines():
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3 or not any(marker in parts[2] for marker in command_markers):
            continue
        pid = int(parts[0])
        if pid in known:
            continue
        command = parts[2]
        marker = next(value for value in command_markers if value in command)
        task_id = (
            "chess_rook_lift_v1"
            if "act-" in marker
            else "chess_pick_place_groot_v1"
            if "groot-" in marker
            else "scripted_grasp_probe"
        )
        kind = (
            "training"
            if "train" in marker
            else "dataset"
            if "export" in marker
            else "evaluation"
        )
        if (task_id, kind) in known_activity_keys:
            continue
        row = {
            "schema_version": "sim2claw.studio_discovered_process.v1",
            "id": f"process-{pid}",
            "kind": kind,
            "title": _title(marker.removeprefix("sim2claw ")),
            "task_id": task_id,
            "status": "running",
            "phase": "Running · progress heartbeat unavailable",
            "current": None,
            "total": None,
            "progress": None,
            "pid": pid,
            "elapsed": parts[1],
            "detail": command,
            "metrics": {},
            "episode_id": None,
            "source": "process_scan",
            "physical_authority": False,
        }
        if "groot-export" in marker:
            row.update(_groot_export_progress(repo_root, command))
        rows.append(row)
    return rows


def build_catalog(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Build the current task/episode/process view without mutating artifacts."""

    contracts: dict[str, dict[str, Any]] = {}
    config_paths: dict[str, Path] = {}
    for path in sorted((repo_root / "configs" / "tasks").glob("*.json")):
        contract = _read_json(path)
        task_id = str(contract.get("task_id") or path.stem)
        contracts[task_id] = contract
        config_paths[task_id] = path

    episodes = (
        _ranked_grasp_episodes(repo_root)
        + _dataset_episodes(repo_root, contracts)
        + _act_episodes(repo_root, contracts)
        + _grasp_episodes(repo_root)
        + _teleop_episodes(repo_root)
        + _current_dual_camera_episodes(repo_root)
        + _physical_canary_episodes(repo_root)
        + _bidirectional_terminal_boundary_episodes(repo_root)
        + _hil_identifiability_episodes(repo_root)
        + build_physical_release_episodes(repo_root, media_url)
    )
    episodes.sort(key=lambda row: (str(row["task_id"]), int(row["sequence"])))

    task_ids = set(contracts) | {str(row["task_id"]) for row in episodes}
    tasks: list[dict[str, Any]] = []
    title_overrides = {
        "chess_pick_place_groot_v1": "Chess pick + place",
        "chess_rook_lift_v1": "Rook lift",
        PHYSICAL_EPISODE_LIBRARY_TASK: "Physical pawn episodes",
        CURRENT_MEASUREMENT_TASK: "Current 100 mm measurement",
        "scripted_grasp_probe": "Scripted grasp probe",
        "pawn_bg_ranked_grasp_v3": "Top pawn grasp replays",
        "pawn_bg_rubber_sliding2_sensitivity": "Rubber friction sensitivity",
        PHYSICAL_CANARY_TASK: "Physical canary observations",
        BIDIRECTIONAL_TERMINAL_TASK: "Bidirectional pawn-push boundary",
    }
    for task_id in sorted(task_ids):
        contract = contracts.get(task_id, {})
        task_episodes = [row for row in episodes if row["task_id"] == task_id]
        proof_class = str(
            contract.get("proof_class")
            or (task_episodes[0]["proof_class"] if task_episodes else "simulation")
        )
        tasks.append(
            {
                "id": task_id,
                "title": title_overrides.get(task_id, _title(task_id)),
                "role": (
                    "Recorded evidence"
                    if task_id == PHYSICAL_EPISODE_LIBRARY_TASK
                    else "Physical diagnostic observation"
                    if task_id == PHYSICAL_CANARY_TASK
                    else "Terminal safety evidence"
                    if task_id == BIDIRECTIONAL_TERMINAL_TASK
                    else _task_role(contract)
                    if contract
                    else "Simulation probe"
                ),
                "description": (
                    "Seven consequence-ranked, action-frozen V3 simulator replays; partial outcomes only, with zero strict task successes."
                    if task_id == "pawn_bg_ranked_grasp_v3"
                    else (
                        "All retained C922 physical recordings with a camera-matched "
                        "simulator twin wherever the action-frozen MuJoCo replay "
                        "has been generated."
                    )
                    if task_id == PHYSICAL_EPISODE_LIBRARY_TASK
                    else (
                        "Current owner-authorized physical replay observations, "
                        "kept diagnostic-only until evaluator-owned task and "
                        "measurement prerequisites are satisfied."
                    )
                    if task_id == CURRENT_MEASUREMENT_TASK
                    else (
                        "Receipt-verified follower canary observation with exact action bytes and "
                        "diagnostic dual-camera evidence; no task, metric, or policy authority."
                    )
                    if task_id == PHYSICAL_CANARY_TASK
                    else (
                        "Fresh RGB and frozen exclusion geometry reject all "
                        "ten preregistered cases before action compilation."
                    )
                    if task_id == BIDIRECTIONAL_TERMINAL_TASK
                    else "Frozen sliding-friction 2.0 sensitivity replays; diagnostic only because the all-episode EE RMS guard fails."
                    if task_id == "pawn_bg_rubber_sliding2_sensitivity"
                    else
                    _task_description(contract)
                    if contract
                    else "A deterministic simulator inspection sequence."
                ),
                "proof_class": proof_class,
                "proof_label": _proof_label(proof_class),
                "frozen": bool(contract.get("frozen_before_training", False)),
                "episode_count": len(task_episodes),
                "passed_count": sum(row["status"] == "passed" for row in task_episodes),
                "failed_count": sum(row["status"] == "failed" for row in task_episodes),
                "physical_authority": False,
                "config_updated_at": (
                    _iso_timestamp(config_paths[task_id])
                    if task_id in config_paths
                    else None
                ),
            }
        )

    studio_asset_root = Path(__file__).with_name("studio_web") / "assets" / "workcell"
    studio_asset_receipt = _read_json(studio_asset_root / "receipt.json")
    studio_asset_sources = studio_asset_receipt.get("sources", {})
    asset_revision = hashlib.sha256(
        json.dumps(
            studio_asset_sources,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:8]
    capture_paths = sorted((repo_root / "configs" / "polycam").glob("*.json"))
    capture_config = _read_json(capture_paths[0]) if capture_paths else {}
    scene_estimates = capture_config.get("simulation_estimates", {})
    board_estimate = scene_estimates.get("board", {})
    background_estimate = scene_estimates.get("background", {})
    workspace_pose = scene_estimates.get("workspace_pose", {})
    board_local = board_estimate.get(
        "center_in_table_frame_xy_m", [0.0, 0.0]
    )
    robotward_displacement = board_estimate.get(
        "robotward_displacement_from_previous_pose_m"
    )
    board_pose_label = (
        f"{round(float(robotward_displacement) * 1000):d} mm robotward"
        if robotward_displacement is not None
        else "Current registration"
    )
    robot_estimates = {
        str(row.get("name")): row
        for row in scene_estimates.get("robots", [])
        if isinstance(row, dict)
    }
    simulations = [
        {
            "id": board_estimate.get("scene_id", "unversioned_workcell_scene"),
            "title": "Chess table workcell",
            "subtitle": "MuJoCo · dual SO-101 · 16 sparse pawns",
            "piece_layout": "sparse_two_sided_pawns",
            "piece_layout_id": "two_sided_sparse_pawns_rows_1_2_7_8_v1",
            "workcell_pose_id": board_estimate.get("pose_id"),
            "workspace_pose_id": workspace_pose.get("pose_id"),
            "board_center_in_table_frame_xy_m": board_local,
            "board_pose_label": board_pose_label,
            "fiducial_pose_id": background_estimate.get("fiducial_pose_id"),
            "fiducial_center_in_table_frame_xy_m": background_estimate.get(
                "fiducial_center_in_table_frame_xy_m"
            ),
            "status": "simulation_ready",
            "task_count": len(tasks),
            "robot_count": 2,
            "physical_authority": False,
            "poster_url": "/assets/workcell/studio-overview.png",
            "poster_camera": "studio_overview",
            "mug_inspection_url": "/assets/workcell/studio-mug.png",
            "mug_inspection_camera": "studio_mug",
            "visual_props": [
                {
                    "id": "antler_mug",
                    "title": "Antler mug",
                    "placement": "left_window_sill",
                    "physical_authority": False,
                }
            ],
            "asset_revision": asset_revision,
        }
    ]
    robots = []
    for side in ("left", "right"):
        estimate = robot_estimates.get(side, {})
        mount = estimate.get("mount_in_table_frame_xyz_m") or []
        board_offset = None
        if mount and board_local:
            board_offset = abs(float(mount[0]) - float(board_local[0]))
        robots.append(
            {
                "id": f"so101_{side}",
                "title": f"{side.capitalize()} SO-101",
                "side": side,
                "role": estimate.get("role") or f"{side.capitalize()} scene arm",
                "model": "RobotStudio SO-101",
                "mode": "MuJoCo simulation",
                "status": "available_in_scene",
                "physical_authority": False,
                "poster_url": f"/assets/workcell/studio-{side}.png",
                "poster_camera": f"studio_{side}",
                "mount_in_table_frame_xyz_m": mount,
                "board_centerline_offset_m": board_offset,
                "alignment_confidence": estimate.get("confidence"),
            }
        )

    processes = _registered_processes(repo_root)
    processes.extend(_system_processes(repo_root, processes))
    processes.sort(
        key=lambda row: (
            row.get("status") != "running",
            str(row.get("started_at", "")),
        )
    )
    active = [row for row in processes if row.get("status") == "running"]

    project_state = _read_json(repo_root / "docs" / "autonomous-workflow" / "project_state.json")
    calibrations = build_calibration_assets(repo_root, media_url)
    return {
        "schema_version": "sim2claw.studio_catalog.v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "project": {
            "name": "sim2claw",
            "workspace": repo_root.name,
            "active_campaign": project_state.get("active_campaign"),
            "training_lock": project_state.get("training_lock"),
            "physical_authority": False,
            "proof_notice": (
                "Visual replay is evidence inspection, not robot or promotion authority."
            ),
        },
        "summary": {
            "tasks": len(tasks),
            "episodes": len(episodes),
            "passed_episodes": sum(row["status"] == "passed" for row in episodes),
            "active_processes": len(active),
            "robots": len(robots),
            "calibration_assets": len(calibrations),
        },
        "tasks": tasks,
        "episodes": episodes,
        "processes": processes,
        "simulations": simulations,
        "robots": robots,
        "calibrations": calibrations,
    }
