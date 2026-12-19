import hashlib
import json
from pathlib import Path

import pytest

from sim2claw.visible_divergence_studio import (
    EXPECTED_MEASURED_CURVES_SCHEMA,
    EXPECTED_MEASURED_TRACE_SCHEMA,
    VisibleDivergenceStudioError,
    _build_verified_diagnostics,
    load_visible_divergence_studio,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_visible_divergence_projection_is_hash_verified_and_read_only() -> None:
    projection = load_visible_divergence_studio(repo_root=REPO_ROOT)
    assert projection["available"] is True
    assert projection["read_only"] is True
    assert projection["physical_authority"] is False
    assert projection["global_mapping_approved"] is False
    assert projection["physics_success_claim"] is False
    assert projection["task_success_claim"] is False
    assert projection["transfer_claim"] is False
    assert projection["timeline"]["frame_count"] == 531
    assert projection["timeline"]["fps"] == 20
    assert projection["default_variant"] == "measured_state"
    assert projection["observation_conditioned"] is True
    assert projection["action_only_transfer"] is False
    assert set(projection["variants"]) == {
        "measured_state",
        "identified_plant",
    }
    assert projection["divergence_boundary"]["sample_interval"] == [232, 247]
    assert projection["registered_planar_endpoints"]["initial"]["pixel_error"] < 11
    assert projection["registered_planar_endpoints"]["terminal"]["pixel_error"] > 45
    assert (
        projection["trajectory_comparison"][
            "identified_minus_measured_end_effector_rms_mm"
        ]
        > 7
    )
    assert all(row["url"].startswith("/media/") for row in projection["media"].values())


def test_visible_divergence_projection_fails_closed_without_receipts(
    tmp_path: Path,
) -> None:
    with pytest.raises((OSError, VisibleDivergenceStudioError)):
        load_visible_divergence_studio(repo_root=tmp_path)


def test_visible_divergence_surface_has_shared_controls_and_mobile_layout() -> None:
    html = (REPO_ROOT / "src/sim2claw/studio_web/visible-divergence.html").read_text()
    css = (REPO_ROOT / "src/sim2claw/studio_web/visible-divergence.css").read_text()
    script = (REPO_ROOT / "src/sim2claw/studio_web/visible-divergence.js").read_text()
    assert 'id="physical-video"' in html
    assert 'id="simulator-video"' in html
    assert 'id="scrubber"' in html
    assert 'id="jump-divergence"' in html
    assert 'id="pawn-track-canvas"' in html
    assert 'id="residual-canvas"' in html
    assert 'id="residual-proof-badge"' in html
    assert "MuJoCo FK · not physical mocap" in html
    assert 'data-variant="measured_state"' in html
    assert 'data-variant="identified_plant"' in html
    assert "@media (max-width: 760px)" in css
    assert ".diagnostics-deck" in css
    assert 'fetch("/api/visible-divergence"' in script
    assert "synchronize(true)" in script
    assert "applyVariant" in script
    assert "drawPawnTrack" in script
    assert "drawResidualChart" in script


def test_build_verified_diagnostics_computes_signed_residuals_and_fails_closed(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "outputs" / "or34"
    out_dir.mkdir(parents=True)

    rows = []
    curve_rows = []
    for i in range(4):
        measured = [10.0, 20.0, 30.0, 40.0, 50.0, 5.0]
        identified = [11.0, 18.0, 30.0, 40.0, 50.0, 5.0] if i < 3 else [10.0, 20.0, 33.0, 40.0, 50.0, 5.0]
        rows.append(
            {
                "sample_index": i,
                "source_timestamp_seconds": i * 0.05,
                "raw_measured_physical": measured,
                "identified_applied_physical": identified,
                "selected_pawn_position_m": [0.1 + i * 0.01, -0.05, 0.02],
                "selected_pawn_tilt_degrees": float(i * 5.0),
            }
        )
        curve_rows.append(
            {
                "sample_index": i,
                "affine_motion_energy_residual": 0.01 * i,
                "motion_energy_residual_threshold": 0.05,
            }
        )

    trace_path = out_dir / "trace.json"
    trace_path.write_text(
        json.dumps({"schema_version": EXPECTED_MEASURED_TRACE_SCHEMA, "rows": rows}),
        encoding="utf-8",
    )
    curves_path = out_dir / "motion_curves.json"
    curves_path.write_text(
        json.dumps({"schema_version": EXPECTED_MEASURED_CURVES_SCHEMA, "rows": curve_rows}),
        encoding="utf-8",
    )
    trace_sha = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    curves_sha = hashlib.sha256(curves_path.read_bytes()).hexdigest()

    diag = _build_verified_diagnostics(
        repo_root=tmp_path,
        output_root=out_dir,
        outputs={
            "trace_path": trace_path.name,
            "trace_sha256": trace_sha,
            "motion_curves_path": curves_path.name,
            "motion_curves_sha256": curves_sha,
        },
        trajectory={
            "identified_minus_measured_end_effector_rms_mm": 7.39,
            "identified_minus_measured_end_effector_p95_mm": 15.17,
        },
        result={
            "physical_contact_interval_samples": [1, 2],
            "physical_lift_interval_samples": [2, 3],
        },
        pawn_motion=1,
        physical_lift=2,
        expected_frame_count=4,
    )
    assert diag["available"] is True
    assert diag["simulation_fk_only"] is True
    assert diag["physical_mocap"] is False
    # Signed residuals preserve sign: +1.0 on joint 0, -2.0 on joint 1 for samples 0..2
    assert diag["signed_joint_residuals_deg"][0] == [1.0, 1.0, 1.0, 0.0]
    assert diag["signed_joint_residuals_deg"][1] == [-2.0, -2.0, -2.0, 0.0]
    assert diag["signed_joint_residuals_deg"][2] == [0.0, 0.0, 0.0, 3.0]
    assert diag["summary"]["clip_max_abs_joint_deg"] == pytest.approx(3.0)
    assert diag["sim_pawn_xyz_mm"][0] == [100.0, -50.0, 20.0]
    assert diag["motion_energy_threshold"] == pytest.approx(0.05)

    # Tampered trace hash must fail closed
    with pytest.raises(VisibleDivergenceStudioError, match="hash mismatch"):
        _build_verified_diagnostics(
            repo_root=tmp_path,
            output_root=out_dir,
            outputs={"trace_path": trace_path.name, "trace_sha256": "0" * 64},
            trajectory={},
            result={},
            pawn_motion=1,
            physical_lift=2,
            expected_frame_count=4,
        )

    # Omitted trace returns honest unavailable state without fabricating data
    missing = _build_verified_diagnostics(
        repo_root=tmp_path,
        output_root=out_dir,
        outputs={},
        trajectory={},
        result={},
        pawn_motion=1,
        physical_lift=2,
        expected_frame_count=4,
    )
    assert missing["available"] is False
    assert missing["physical_mocap"] is False


def test_studio_replay_exposes_fk_topview_dock_with_honest_badge() -> None:
    html = (REPO_ROOT / "src/sim2claw/studio_web/index.html").read_text()
    script = (REPO_ROOT / "src/sim2claw/studio_web/studio.js").read_text()
    three_script = (REPO_ROOT / "src/sim2claw/studio_web/studio3d.js").read_text()
    assert 'id="fk-topview-dock"' in html
    assert 'id="fk-topview-canvas"' in html
    assert "MuJoCo FK projection · not physical mocap" in html
    assert "renderFkTopView" in script
    assert "onSpatialFrame" in three_script
