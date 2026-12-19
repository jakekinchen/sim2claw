"""Dead-simple CLI entrypoints for `sim2claw control` and `sim2claw arm`."""

from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

from .arm import SO101Arm
from .chess_transfer import run_transfer
from .poses import JOINTS
from .server import run_server


def _parse_joints_arg(raw: list[str] | None) -> list[str] | None:
    if not raw:
        return None
    out: list[str] = []
    for item in raw:
        for part in item.split(","):
            name = part.strip()
            if name:
                out.append(name)
    return out or None


def _parse_targets(items: Sequence[str]) -> dict[str, float]:
    targets: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected joint=value, got {item!r}")
        name, val = item.split("=", 1)
        targets[name.strip()] = float(val.strip())
    if not targets:
        raise ValueError("Provide at least one joint=value target")
    return targets


def _format_state(state_dict: dict[str, Any]) -> str:
    pos = state_dict.get("positions") or {}
    raw = state_dict.get("raw") or {}
    trq = state_dict.get("torque_enabled") or {}
    tmp = state_dict.get("temperature_c") or {}
    lod = state_dict.get("load") or {}
    mode = str(state_dict.get("mode", "live")).upper()
    awake = bool(state_dict.get("awake")) or any(v == 1 for v in trq.values())
    lines = [f"SO-101 ({mode})  {'AWAKE' if awake else 'ASLEEP'}"]
    for j in JOINTS:
        unit = "%" if j == "gripper" else "°"
        p = f"{pos[j]:6.1f}{unit}" if j in pos else "   -- "
        r = f"{int(round(raw[j])):4d}" if j in raw else "  --"
        t = f"{int(round(tmp[j])):2d}°C" if j in tmp else "--°C"
        l = f"{int(round(abs(lod[j]))):3d}%" if j in lod else " --%"
        on = "ON " if trq.get(j) == 1 else "off"
        lines.append(f"  {j:14s} {p:>8s}  raw={r}  torque={on}  {t}  load={l}")
    return "\n".join(lines)


def run_control_command(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sim2claw control", description="Run the SO-101 web control server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4174)
    parser.add_argument("--sim", action="store_true", help="Use simulated MockArmBus instead of live serial bus.")
    parser.add_argument("--port-serial", "--serial-port", dest="serial_port", default=None, help="Serial device path.")
    args = parser.parse_args(argv)
    run_server(host=args.host, port=args.port, sim=args.sim, serial_port=args.serial_port)
    return 0


def run_arm_command(argv: Sequence[str] | None = None) -> int:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--sim", action="store_true", default=argparse.SUPPRESS)
    shared.add_argument("--serial-port", "--port-serial", dest="serial_port", default=argparse.SUPPRESS)
    shared.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(prog="sim2claw arm", description="Direct CLI control for the SO-101 arm.")
    parser.add_argument("--sim", action="store_true", default=False)
    parser.add_argument("--serial-port", "--port-serial", dest="serial_port", default=None)
    parser.add_argument("--json", action="store_true", dest="as_json", default=False)
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("status", parents=[shared], help="Read and display arm telemetry.")

    p_wake = sub.add_parser("wake", parents=[shared], help="Enable torque smoothly.")
    p_wake.add_argument("--joints", nargs="+", default=None, help="Subset of joints (space or comma separated).")
    p_wake.add_argument("--ramp", type=float, default=0.4)

    p_sleep = sub.add_parser("sleep", parents=[shared], help="Soft-ramp torque down and sleep.")
    p_sleep.add_argument("--ramp", type=float, default=1.0)

    p_park = sub.add_parser("park", parents=[shared], help="Fold smoothly to rest pose and sleep.")
    p_park.add_argument("--duration", type=float, default=2.0)
    p_park.add_argument("--ramp", type=float, default=1.2)

    p_unfold = sub.add_parser("unfold", parents=[shared], help="Unfold smoothly to ready pose.")
    p_unfold.add_argument("--duration", type=float, default=1.8)

    sub.add_parser("estop", parents=[shared], help="Immediate torque disable on all 6 motors.")

    p_step = sub.add_parser("step", parents=[shared], help="Move one joint by a relative delta.")
    p_step.add_argument("joint")
    p_step.add_argument("delta", type=float)
    p_step.add_argument("--single", action="store_true", help="Only energize this single joint.")
    p_step.add_argument("--duration", type=float, default=0.5)

    p_move = sub.add_parser("move", parents=[shared], help="Move joints to target positions (joint=val ...).")
    p_move.add_argument("targets", nargs="+")
    p_move.add_argument("--duration", type=float, default=1.0)

    p_xfer = sub.add_parser("transfer", parents=[shared], help="Run chess square-to-square transfer.")
    p_xfer.add_argument("from_sq", nargs="?", default="C1")
    p_xfer.add_argument("to_sq", nargs="?", default="C2")
    p_xfer.add_argument("--no-park", action="store_true")
    p_xfer.add_argument("--speed", type=float, default=1.0)

    args = parser.parse_args(argv)
    arm = SO101Arm(port=args.serial_port, sim=args.sim)
    arm.connect()
    try:
        if args.action == "status":
            result: Any = arm.read_state().to_dict()
        elif args.action == "wake":
            result = arm.wake(joints=_parse_joints_arg(args.joints), torque_ramp_s=args.ramp).to_dict()
        elif args.action == "sleep":
            result = arm.sleep(soft_ramp_s=args.ramp).to_dict()
        elif args.action == "park":
            result = arm.park(duration_s=args.duration, soft_ramp_s=args.ramp).to_dict()
        elif args.action == "unfold":
            result = arm.unfold(duration_s=args.duration).to_dict()
        elif args.action == "estop":
            result = arm.estop().to_dict()
        elif args.action == "step":
            result = arm.step_joint(
                args.joint, args.delta, duration_s=args.duration, single_joint_only=args.single, hold=True
            ).to_dict()
        elif args.action == "move":
            result = arm.move_to(_parse_targets(args.targets), duration_s=args.duration, hold=True).to_dict()
        elif args.action == "transfer":
            result = run_transfer(
                arm,
                from_sq=args.from_sq.upper(),
                to_sq=args.to_sq.upper(),
                return_to_park=not args.no_park,
                speed_scale=args.speed,
            )
            print(json.dumps(result, indent=2))
            return 0
        else:
            raise ValueError(f"Unknown action: {args.action}")

        print(json.dumps(result, indent=2) if args.as_json else _format_state(result))
        return 0
    finally:
        arm.disconnect()
