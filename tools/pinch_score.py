"""Score frozen pickup triplets from files only. No physical authority."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from gyroid.vision import wrist_capture as wc
from sim2claw.control import board_observer as bo, chess_transfer as ct
from sim2claw.control import wrist_lowlight as low, wrist_observer as wo
from tools import pinch_reference as ref
from tools.pinch_capture import CAMERAS, COUNT, PHASES, SIDE, calibration_hashes
from tools.pinch_reference import require

LIMIT = ct.GUIDED_PRECLOSE_TOL_MM
ERRORS = (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, cv2.error, np.linalg.LinAlgError)


def difference(a, b):
    return (np.array(a) - b).tolist()


def decision(xy, bound):
    radius = math.hypot(*xy)
    if radius + bound <= LIMIT:
        return "inside"
    return "outside" if radius - bound > LIMIT else "uncertain"


def compare(estimate, truth, bound):
    """Direction describes the negative residual. Classify only resolved signs."""
    error = difference(estimate, truth)
    norm = math.hypot(*estimate)
    dot = float(np.dot(estimate, truth))
    radial = math.hypot(*error)
    return dict(estimate_mm=estimate, signed_error_mm=error, radial_error_mm=radial,
                error_interval_mm=[max(0, radial - bound), radial + bound],
                decision=decision(estimate, 0), reference_decision=decision(truth, bound),
                correction_sign=[int(np.sign(-x)) for x in estimate],
                reference_sign=[int(np.sign(-x)) if abs(x) > bound else None for x in truth],
                direction="same_half_plane" if dot > bound * norm else
                          "opposite" if dot < -bound * norm else "uncertain")


def reference_bracket(frame, samples):
    """The Gyroid wrist API only accepts wrist metadata. Keep the other camera IDs intact."""
    before = [i for i, s in enumerate(samples)
              if s["monotonic"] <= frame["mono"] and s["timestamp"] <= frame["wall"]]
    after = [i for i, s in enumerate(samples)
             if s["monotonic"] >= frame["mono"] and s["timestamp"] >= frame["wall"]]
    # At an exact sample time either adjacent interval may be the tighter one.
    pairs = [(samples[i], samples[j]) for i in before[-2:] for j in after[:2] if i < j]
    require(pairs, "reference outside encoder history")
    a, b = min(pairs, key=lambda pair: pair[1]["monotonic"] - pair[0]["monotonic"])
    require(all(0 < b[k] - a[k] <= wc.MAX_BRACKET_S for k in ("monotonic", "timestamp")),
            "reference encoder history gap")
    return [a["monotonic"], b["monotonic"]]


def read_capture(folder, trial, rig, seen, board, cal, plan_sha256=None):
    manifest = json.loads((folder / "capture.json").read_bytes())
    require(manifest["complete"] is True, manifest.get("failure", "incomplete capture"))
    require(manifest["trial"] == trial, "trial differs from plan")
    require(plan_sha256 and manifest.get("plan_sha256") == plan_sha256, "plan changed since capture")
    require(manifest.get("calibrations") == calibration_hashes(), "calibration changed since capture")
    ident = manifest["identity"]
    require(isinstance(ident["boot"], str) and ident["boot"].strip() and ident["board"] == board.calibration_id
            and manifest["wrist"] == cal.calibration_id, "calibration mismatch")
    cameras = ident["cameras"]
    wrist_uid = json.loads(wo.DEFAULT_WRIST_CALIBRATION_PATH.read_bytes())["unique_id"]
    ids = [cameras[name]["uid"] for name in CAMERAS]
    require(all(isinstance(v, str) and v.strip() for v in ids) and len(set(ids)) == len(ids)
            and cameras[SIDE]["uid"] == rig["camera_uid"] and cameras[wc.WRIST]["uid"] == wrist_uid
            and cameras[wc.OVERHEAD]["uid"] == rig["overhead_uid"], "wrong camera")
    gauges = {check[k] for check in rig["checks"] for k in ("sha256", "overhead_sha256") if k in check}
    rows = manifest["frames"]
    require([r["phase"] for r in rows] == [p for p in PHASES for _ in range(COUNT)], "incomplete triplet")
    history = manifest["history"]
    session, samples = wc.parse_encoder_history(history)
    previous = {}
    groups = {p: [] for p in PHASES}
    times, clocks = [], []
    for i, row in enumerate(rows):
        phase, views = row["phase"], row["views"]
        images = {}
        for camera in CAMERAS:
            m = views[camera]
            require(m["camera"] == camera and m["camera_unique_id"] == cameras[camera]["uid"],
                    "capture camera mismatch")
            require(type(m["seq"]) is int and m["seq"] >= 0 and
                    all(wc._finite_real(m[k]) and m[k] > 0 for k in ("wall", "mono", "received_wall"))
                    and -wc.MAX_FUTURE_WALL_S <= m["received_wall"] - m["wall"] <= wc.MAX_FRAME_AGE_S,
                    "invalid exposure or delivery time")
            if camera in previous:
                require(all(previous[camera][k] < m[k] for k in ("seq", "wall", "mono")), "reordered exposure")
            previous[camera] = m
            data = (folder / f"{phase}-{i % COUNT}-{camera}.jpg").read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            require(digest not in gauges, "changed or reused gauge image")
            require(digest == m["sha256"] and digest not in seen, "changed or duplicate frame")
            seen.add(digest)
            images[camera] = cv2.cvtColor(wc.decode(data), cv2.COLOR_RGB2BGR)
            clocks.append(m["wall"] - m["mono"])
            times.append(m["mono"])
        require(np.ptp(times[-len(CAMERAS):]) <= ref.positive(rig["max_view_skew_s"]), "view skew")
        # Use the original dual-clock bracket logic without a survey station.
        bracket = wc.bracket_exposure(views[wc.WRIST], history, session=session)
        bracket["reference_brackets"] = {k: reference_bracket(views[k], samples) for k in (SIDE, wc.OVERHEAD)}
        times.extend([bracket["before"]["monotonic"], bracket["after"]["monotonic"]])
        for endpoints in bracket["reference_brackets"].values():
            times.extend(endpoints)
        groups[phase].append((bracket, images))
    require(samples[0]["monotonic"] <= min(times) and samples[-1]["monotonic"] >= max(times),
            "reference outside encoder history")
    lo = max(s["monotonic"] for s in samples if s["monotonic"] <= min(times))
    hi = min(s["monotonic"] for s in samples if s["monotonic"] >= max(times))
    window = [s for s in samples if lo <= s["monotonic"] <= hi]
    clocks.extend(s["timestamp"] - s["monotonic"] for s in window)
    require(np.ptp(clocks) <= wc.MAX_CLOCK_SKEW_S, "clock step")
    require(all(0 < b["monotonic"] - a["monotonic"] <= wc.MAX_BRACKET_S
                for a, b in zip(window, window[1:])), "encoder history gap")
    joints = np.array([[s["positions"][j] for j in wc.JOINTS] for s in window])
    require(np.ptp(joints, axis=0).max() <= wc.MAX_JOINT_DRIFT_DEG, "motion across triplet")
    require(joints[:, -1].min() >= 18, "not open preclose")
    return groups, dict(session=session, samples=len(window), median=np.median(joints, axis=0).tolist(),
                        range=np.ptp(joints, axis=0).tolist(), elapsed_s=hi-lo)


def phase_estimate(frames, phase, square, board, cal, observer):
    poses, fks, overhead, signals, timing = [], [], [], [], []
    overhead_rejections = []
    for m, images in frames:
        image = images[wc.WRIST]
        p90 = float(np.percentile(cv2.cvtColor(image[::3, ::3], cv2.COLOR_BGR2GRAY), 90))
        signals.append(p90)
        sample = min((m["before"], m["after"]), key=lambda s: abs(s["monotonic"] - m["mono"]))
        q = sample["positions"]
        fk = ct._pinch_rel_square_mm(q, square, board)
        fks.append(fk)
        a = ct.pawn_alignment(q, board)
        pose = low.PoseContext(fk_z_mm=fk[2], jaw_yaw_deg=a["yaw_deg"], pitch_tilt_deg=a["tilt_deg"],
                               positions_deg=q, frame_seq=m["seq"], t_exposure_mono=m["mono"],
                               pose_skew_ms=1000 * (sample["monotonic"] - m["mono"]))
        poses.append((image, pose))
        timing.append(dict(seq=m["seq"], before=m["before"]["monotonic"], after=m["after"]["monotonic"],
                           reference_brackets=m["reference_brackets"],
                           exposure=m["mono"], uncertainty=m["timing_uncertainty"]))
        if observer is not None:
            try:
                result = observer._observe_single_frame(images[wc.OVERHEAD], [square], from_sq=square)
                sq = result["squares"].get(square, {})
                if result["reg_valid"] and sq.get("status") == "occupied" and sq.get("foot_refined"):
                    overhead.append(ref.coordinates([sq["df_mm"], sq["dr_mm"]], (2,)).tolist())
                else:
                    overhead_rejections.append(sq.get("reason") or result.get("reg_reason") or "no refined base")
            except ERRORS as exc:
                overhead_rejections.append(str(exc))
    est = low.estimate_preclose_multiframe(poses, cal=cal)
    wrist = None
    if est.ok and est.pawn_detected:
        wrist = ref.coordinates([est.df_err_mm, est.dr_err_mm], (2,)).tolist()
        ref.positive(est.uncertainty_mm)
    fk = np.median(fks, axis=0).tolist()
    ok_light = all(57 <= v <= 67 if phase == "dim" else v >= 90 for v in signals)
    return dict(p90=signals, timing=timing, fk_mm=fk, light_ok=ok_light,
                overhead_rejections=overhead_rejections if observer is not None else ["no optics profile"],
                overhead_views=len(overhead), overhead_mm=np.median(overhead, axis=0).tolist()
                if len(overhead) == COUNT else None, rejection=est.rejection_reasons,
                wrist_mm=wrist, wrist_model_uncertainty_mm=est.uncertainty_mm if wrist else None,
                frames_used=est.frames_used)


def score_trial(root, trial, rig, seen, observer, out):
    square = trial["square"]
    board, cal = ct.load_board_calibration(), wo.load_wrist_calibration()
    folder = root / trial["id"]
    groups, out["encoder"] = read_capture(folder, trial, rig, seen, board, cal, out.get("plan_sha256"))
    phases = out["phases"] = {}
    for phase, frames in groups.items():
        phases[phase] = phase_estimate(frames, phase, square, board, cal, observer)
    bright, dim, last = [phases[p] for p in PHASES]
    require(all(p["light_ok"] for p in phases.values()), "wrong lighting")
    out["gauge"] = ref.validate(rig, root, square, set())
    bounds = out["gauge"]["bounds_mm"]
    bound = sum(bounds.values())
    center = bo.square_center_mm(square, (board.pitch_file_mm, board.pitch_rank_mm))
    height = ref.positive(rig["height_mm"])
    tolerance = ref.positive(rig["height_tolerance_mm"])
    for check in rig.get("checks", []):
        if check["square"] == square:
            require(math.dist(check["pawn"][:2], center) < 20 and abs(check["pawn"][2]) <= bounds["pawn"]
                    and abs(check["jaw"][2] - height) <= tolerance,
                    "gauge outside surveyed site or height")
    measures = []
    for name, frames in groups.items():
        p = phases[name]
        points = [ref.stereo(images[SIDE], images[wc.OVERHEAD], rig)
                  if "stereo" in rig else ref.measure(images[SIDE], rig) for _, images in frames]
        measures.extend(points)
        p["side"] = points
        jaw, pawn = [np.median([m[b] for m in points], axis=0) for b in ("jaw", "pawn")]
        p["jaw_mm"], p["pawn_mm"] = difference(jaw[:2], center), difference(pawn[:2], center)
        p["reference_mm"] = difference(jaw[:2], pawn[:2])
        p["reference_bound_mm"] = bound
    for b in bounds:
        spread = max(math.dist(u[b], v[b]) for u, v in combinations(measures, 2))
        out[b + "_spread_mm"] = spread
        require(spread <= 2 * bounds[b], f"{b} moved or inconsistent")
    for m in measures:
        require(abs(m["pawn"][2]) <= bounds["pawn"] and math.dist(m["pawn"][:2], center) < 20,
                "pawn outside trial square or off board")
        require(abs(m["jaw"][2] - height) <= tolerance,
                "outside surveyed working height")
    for p in phases.values():
        p["fk_minus_pawn"] = compare(difference(p["fk_mm"][:2], p["pawn_mm"]), p["reference_mm"], bound)
        p["fk_jaw_error_mm"] = difference(p["fk_mm"][:2], p["jaw_mm"])
        if p["overhead_mm"] is not None:
            p["fk_minus_overhead"] = compare(difference(p["fk_mm"][:2], p["overhead_mm"]), p["reference_mm"], bound)
            p["overhead_pawn_error_mm"] = difference(p["overhead_mm"], p["pawn_mm"])
        if p["wrist_mm"] is not None:
            p["wrist"] = compare(p["wrist_mm"], p["reference_mm"], bound)
    require(all("wrist" in p for p in phases.values()), "wrist rejected")
    out["bright_repeat_mm"] = math.dist(bright["wrist_mm"], last["wrist_mm"])
    require(out["bright_repeat_mm"] <= sum(ref.positive(p["wrist_model_uncertainty_mm"]) for p in (bright, last)),
            "bright disagreement")
    baseline = np.mean([bright["wrist_mm"], last["wrist_mm"]], axis=0)
    out["dim_shift_mm"] = difference(dim["wrist_mm"], baseline)
    out["dim_error_shift_mm"] = difference(dim["wrist"]["signed_error_mm"], np.mean(
        [bright["wrist"]["signed_error_mm"], last["wrist"]["signed_error_mm"]], axis=0))
    out["decision_changed"] = len({p["wrist"]["decision"] for p in phases.values()}) > 1
    out["direction_flip"] = any(np.dot(dim["wrist_mm"], p["wrist_mm"]) < 0 for p in (bright, last))
    out["dim_minus_bright_error_mm"] = dim["wrist"]["radial_error_mm"] - np.mean(
        [p["wrist"]["radial_error_mm"] for p in (bright, last)]).item()
    delta = out["dim_minus_bright_error_mm"]
    out["dim_minus_bright_interval_mm"] = [delta - 2 * bound, delta + 2 * bound]
    out["accepted"] = True


def rate(numerator: int, denominator: int) -> dict:
    return dict(count=numerator, total=denominator,
                fraction=numerator / denominator if denominator else None)


def error_rates(observations: list[dict]) -> dict:
    # A resolved vector can point backwards even when inside the deadband.
    # Report that separately from a wrong proposed correction.
    resolved = [o for o in observations if o["reference_decision"] != "uncertain"]
    directions = [o for o in observations if o["direction"] != "uncertain"]
    outside = [o for o in resolved if o["decision"] == o["reference_decision"] == "outside"]
    proposed = [o for o in outside if o["direction"] != "uncertain"]
    return dict(
        wrong_decision=rate(sum(o["decision"] != o["reference_decision"] for o in resolved), len(resolved)),
        wrong_direction=rate(sum(o["direction"] == "opposite" for o in directions), len(directions)),
        wrong_correction_direction=rate(sum(o["direction"] == "opposite" for o in proposed), len(proposed)),
        direction_unresolved=len(observations) - len(directions),
        correction_direction_unresolved=len(outside) - len(proposed),
    )


def summarize(rows):
    paired = [r for r in rows if r["accepted"]]
    result = dict(planned=len(rows), paired=len(paired),
                  unpaired=rate(len(rows) - len(paired), len(rows)),
                  missing=rate(sum(r.get("failure") == "missing evidence" for r in rows), len(rows)),
                  rejections=dict(Counter(r["failure"] for r in rows if not r["accepted"])),
                  decision_changes=sum(r["decision_changed"] for r in paired),
                  direction_flips=sum(r["direction_flip"] for r in paired))
    if paired:
        result["median_dim_minus_bright_error_mm"] = float(np.median(
            [r["dim_minus_bright_error_mm"] for r in paired]))
        result["median_dim_minus_bright_interval_mm"] = np.median(
            [r["dim_minus_bright_interval_mm"] for r in paired], axis=0).tolist()
        result["mean_dim_error_shift_mm"] = np.mean([r["dim_error_shift_mm"] for r in paired], axis=0).tolist()
    for phase in PHASES:
        usable = [r["phases"][phase] for r in paired]
        captured = [r["phases"][phase] for r in rows if phase in r.get("phases", {})]
        valid = [p for p in captured if p["light_ok"]]
        stats = result[phase] = dict(captured=len(captured), light_valid=len(valid),
                                   wrist_rejected=rate(sum(p["wrist_mm"] is None for p in valid), len(valid)),
                                   wrist_available=sum(p["wrist_mm"] is not None for p in valid),
                                   wrist_rejections=dict(Counter(reason for p in valid for reason in p["rejection"])))
        for method in ("wrist", "fk_minus_pawn", "fk_minus_overhead"):
            observations = [p[method] for p in usable if method in p]
            errors = [o["radial_error_mm"] for o in observations]
            stats[method] = dict(n=len(errors), rates=error_rates(observations),
                median_p90_mm=np.percentile(errors, [50, 90]).tolist() if errors else None,
                mean_signed_mm=np.mean([o["signed_error_mm"] for o in observations], axis=0).tolist() if errors else None,
                ambiguous=sum(o["reference_decision"] == "uncertain" for o in observations),
                wrong_decisions=sum(o["reference_decision"] not in ("uncertain", o["decision"]) for o in observations),
                opposite=sum(o["direction"] == "opposite" for o in observations))
    return result


def score(plan_path: Path) -> dict:
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    root = plan_path.parent
    trials = plan["trials"]
    require(trials and len({t["id"] for t in trials}) == len(trials), "empty plan or duplicate trials")
    for axis in ("session", "square", "approach"):
        labels = plan["holdout"].get(axis)
        require(isinstance(labels, list) and all(isinstance(v, str) and v.strip() for v in labels),
                "invalid holdout labels")
    require("D2" in plan["holdout"]["square"], "reserve D2")
    observer = None
    if "optics" in plan:
        path = root / plan["optics"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == plan["optics_sha256"], "wrong overhead profile")
        observer = bo.GyroidBoardObserver(optics_path=path, use_world_state_fast_path=False,
                                          frame_provider=lambda _: None)
    rows, seen = [], set()
    for trial in trials:
        require(all(isinstance(trial[k], str) and trial[k].strip() for k in
                    ("id", "session", "square", "approach")) and Path(trial["id"]).name == trial["id"]
                and trial["id"] != ".." and trial["square"] in ct.VALID_SQUARES, "bad trial")
        axes = [k for k in ("session", "square", "approach") if trial[k] in plan["holdout"][k]]
        row = dict(trial=trial, held_out=axes, accepted=False, plan_sha256=hashlib.sha256(raw).hexdigest())
        rows.append(row)
        try:
            score_trial(root, trial, plan["rig"], seen, observer, row)
        except ERRORS as exc:
            row["failure"] = "missing evidence" if isinstance(exc, FileNotFoundError) else str(exc)
    pairs = []
    for a, b in combinations([r for r in rows if r["accepted"]], 2):
        u, v = a["trial"], b["trial"]
        if (u["approach"] == v["approach"] or u["session"] != v["session"] or u["square"] != v["square"]
                or np.max(np.abs(difference(a["encoder"]["median"], b["encoder"]["median"]))) > wc.MAX_JOINT_DRIFT_DEG):
            continue
        p, q = a["phases"]["bright1"], b["phases"]["bright1"]
        if math.dist(q["pawn_mm"], p["pawn_mm"]) <= 2 * plan["rig"]["pawn_bound_mm"]:
            pairs.append(dict(first=u["id"], second=v["id"], jaw_delta_mm=difference(q["jaw_mm"], p["jaw_mm"]),
                              bound_mm=2 * plan["rig"]["jaw_bound_mm"]))
    return dict(hardware_authority=False, optical_latency_verified=False, plan_sha256=hashlib.sha256(raw).hexdigest(),
                trials=rows, matched_approaches=pairs, overall=summarize(rows),
                development=summarize([r for r in rows if not r["held_out"]]),
                held_out=summarize([r for r in rows if r["held_out"]]),
                by_axis={k: {v: summarize([r for r in rows if r["trial"][k] == v])
                             for v in sorted({t[k] for t in trials} | set(plan["holdout"][k]))}
                         for k in ("session", "square", "approach")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    print(json.dumps(score(parser.parse_args().plan), indent=2, allow_nan=False))
