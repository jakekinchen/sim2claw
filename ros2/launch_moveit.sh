#!/usr/bin/env bash
# Start the planning-only MoveIt 2 stack for one sim2claw arm:
# robot_state_publisher + move_group + the loopback HTTP bridge.
#
# Usage: ros2/launch_moveit.sh [--workcell lab|canonical] [--arm left|right] [--port 8765] [--out DIR]
#
# 1. Generates the URDF/SRDF/MoveIt config from the MuJoCo workcell (default:
#    the capability lab, tool site <arm>_press_tip) into DIR (default
#    ros2/generated/<workcell>-<arm>/; uv environment, MuJoCo never enters the
#    pixi env). Plan with the same workcell model you give MoveItPlanner.
#    Programs that may run beside another stack pass their own --out, so the
#    config paths on the processes' command lines identify this run.
# 2. Activates the pixi ROS 2 environment and starts the three processes on a
#    private, loopback-only ROS graph (ROS_DOMAIN_ID, default 61).
# 3. Runs until one process exits or the script receives SIGINT/SIGTERM, then
#    stops all of them. No trajectory execution, controllers or devices.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
WORKCELL="lab"
ARM="left"
PORT="8765"
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --workcell) WORKCELL="$2"; shift 2 ;;
    --arm) ARM="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$ARM" in left|right) ;; *) echo "--arm must be left or right" >&2; exit 2 ;; esac
case "$WORKCELL" in lab|canonical) ;; *) echo "--workcell must be lab or canonical" >&2; exit 2 ;; esac
case "$PORT" in ''|*[!0-9]*) echo "--port must be a number" >&2; exit 2 ;; esac

if [ ! -d "$HERE/.pixi/envs/default" ]; then
  echo "pixi environment missing: run 'pixi install' in $HERE (see ros2/README.md)" >&2
  exit 3
fi

[ -n "$OUT" ] || OUT="$HERE/generated/$WORKCELL-$ARM"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"  # absolute: the generator runs from the repository root
PID_FILE="$OUT/move_group.pid"
# A pid file left by a launcher that could not clean up names a process that
# is gone or, worse, a reused pid: drop it before anything can read it.
rm -f "$PID_FILE"
echo "[launch] generating MoveIt config for workcell $WORKCELL, arm $ARM into $OUT" >&2
(cd "$REPO" && uv run --locked python -m sim2claw.capability.ros.description \
  --workcell "$WORKCELL" --arm "$ARM" --out "$OUT" >/dev/null)

# Activate the pixi environment without its interactive bash completions.
HOOK="$(pixi shell-hook --manifest-path "$HERE/pixi.toml" --shell bash --change-ps1 false)"
set +u  # the conda activation scripts read unset variables
eval "$(printf '%s\n' "$HOOK" | sed '/bash-completion\/completions/,/^unset _pixi_f$/d')"
set -u

# Private, loopback-only ROS graph (the activation defaults discovery to SUBNET).
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-61}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
# Joint-limit YAML parsing is locale-sensitive on macOS: force '.' decimals.
export LC_NUMERIC=en_US.UTF-8

PIDS=""
MOVE_GROUP_PID=""
# A pid is only signalled while it is still a child of this script: once a
# child has exited and been reaped its pid may be reused by another process.
is_child() {
  [ -n "$1" ] && [ "$(ps -p "$1" -o ppid= 2>/dev/null | tr -d ' ')" = "$$" ]
}
signal_children() {  # signal_children SIGNAL PID...
  sig="$1"; shift
  for pid in "$@"; do
    if is_child "$pid"; then kill "-$sig" "$pid" 2>/dev/null || true; fi
  done
}
cleanup() {
  trap - EXIT INT TERM
  # move_group 2.15.2 (RoboStack osx-arm64) segfaults in rclcpp::Node teardown
  # after a clean SIGINT/SIGTERM shutdown, leaving a macOS crash report each
  # time. It holds no state (planning only), so it is stopped with SIGKILL.
  signal_children KILL $MOVE_GROUP_PID
  signal_children TERM $PIDS
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    alive=""
    for pid in $PIDS; do is_child "$pid" && alive="$alive $pid"; done
    [ -z "$alive" ] && break
    sleep 0.5
  done
  signal_children KILL $PIDS
  wait 2>/dev/null || true
  # Remove the pid file only if it is still the one this launcher wrote.
  if [ -n "$MOVE_GROUP_PID" ] && [ "$(cat "$PID_FILE" 2>/dev/null)" = "$MOVE_GROUP_PID" ]; then
    rm -f "$PID_FILE"
  fi
  # A killed Fast DDS participant leaves shared-memory segments behind in
  # /tmp/boost_interprocess; remove those zombies (segments in use are kept).
  fastdds shm clean >/dev/null 2>&1 || true
  echo "[launch] stopped" >&2
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$CONDA_PREFIX/lib/robot_state_publisher/robot_state_publisher" \
  --ros-args --params-file "$OUT/robot_state_publisher.yaml" &
PIDS="$PIDS $!"
# move_group runs in its own session, so a terminal Ctrl-C reaches only this
# script (whose cleanup stops it) instead of making move_group crash on
# SIGINT. Its pid is published atomically for callers that must make sure it
# is gone; they must confirm the process identity before signalling it.
python -c 'import os, sys; os.setsid(); os.execv(sys.argv[1], sys.argv[1:])' \
  "$CONDA_PREFIX/lib/moveit_ros_move_group/move_group" \
  --ros-args --params-file "$OUT/move_group.yaml" &
MOVE_GROUP_PID=$!
PIDS="$PIDS $!"
printf '%s\n' "$MOVE_GROUP_PID" > "$PID_FILE.tmp.$$"
mv -f "$PID_FILE.tmp.$$" "$PID_FILE"
python "$HERE/sim2claw_moveit_bridge.py" --config "$OUT/bridge.json" --port "$PORT" &
PIDS="$PIDS $!"
echo "[launch] running (pids$PIDS); bridge on http://127.0.0.1:$PORT" >&2

# bash 3.2 has no 'wait -n': poll until any process exits.
while true; do
  for pid in $PIDS; do
    if ! is_child "$pid"; then
      echo "[launch] process $pid exited; stopping the stack" >&2
      exit 1
    fi
  done
  sleep 1
done
