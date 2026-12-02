#!/usr/bin/env bash
# Start the sim2claw ROS 2 simulation node (the MuJoCo capability lab as Kinex
# devices; simulation only) and stop it when this script exits.
#
# Usage: ros2/launch_sim.sh [--no-world]
#
# 1. Unless --no-world, builds Kinex's custom_interfaces when needed
#    (build_kinex_interfaces.sh; skipped with a warning if Kinex is not
#    installed) so the node also serves the sim_world device.
# 2. Activates the pixi `sim` environment, puts ../src on PYTHONPATH (no
#    install) and runs ros2/sim2claw_sim_node.py in its own process group on a
#    private, loopback-only ROS graph (ROS_DOMAIN_ID, default 61).
# 3. Runs until the node exits (this script then exits with the node's status,
#    e.g. 2 for a refused hardware request) or this script gets SIGINT/SIGTERM,
#    then stops the node's process group, runs `fastdds shm clean` (zombie
#    segments, as launch_moveit.sh does) and removes the Fast DDS files that
#    appeared during this run, are ours and nothing holds
#    (fastdds_shm_cleanup.sh).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
WORLD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --no-world) WORLD=0; shift ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ ! -d "$HERE/.pixi/envs/sim" ]; then
  echo "pixi sim environment missing: run 'pixi install -e sim' in $HERE (see ros2/README.md)" >&2
  exit 3
fi

NODE_ARGS=""
INTERFACES="$HERE/generated/kinex_interfaces/install/local_setup.bash"
if [ "$WORLD" = 1 ]; then
  CORE="${SIM2CLAW_KINEX_CORE:-$HOME/.local/share/kinex/install/node_modules/@kinex/core}"
  if [ -f "$CORE/assets/ros/custom_interfaces/package.xml" ]; then
    "$HERE/build_kinex_interfaces.sh"
    NODE_ARGS="--require-world"
  else
    echo "[launch] Kinex not installed at $CORE: no sim_world device" >&2
    WORLD=0
  fi
fi

# Activate the pixi environment without its interactive bash completions.
HOOK="$(pixi shell-hook --manifest-path "$HERE/pixi.toml" -e sim --shell bash --change-ps1 false)"
set +u  # the conda and colcon activation scripts read unset variables
eval "$(printf '%s\n' "$HOOK" | sed '/bash-completion\/completions/,/^unset _pixi_f$/d')"
if [ "$WORLD" = 1 ]; then
  # shellcheck disable=SC1090
  . "$INTERFACES"
fi
set -u

# Private, loopback-only ROS graph (the activation defaults discovery to SUBNET).
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-61}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export LC_NUMERIC=en_US.UTF-8
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
# ROS log files stay with the other generated files, not in ~/.ros/log.
export ROS_LOG_DIR="${ROS_LOG_DIR:-$HERE/generated/ros_logs}"

# Fast DDS keeps shared-memory segments and port files here (boost
# interprocess); remember what exists so cleanup touches only this run's files.
SHM_DIR="/tmp/boost_interprocess"
SHM_SNAPSHOT="$(mktemp "${TMPDIR:-/tmp}/sim2claw-shm-snapshot.XXXXXX")"
"$HERE/fastdds_shm_cleanup.sh" snapshot "$SHM_DIR" > "$SHM_SNAPSHOT"

NODE_PID=""
# The node's pid is only signalled while it is still a child of this script:
# once it has exited and been reaped, its pid (and group id) may be reused.
is_child() {
  [ -n "$1" ] && [ "$(ps -p "$1" -o ppid= 2>/dev/null | tr -d ' ')" = "$$" ]
}
clean_shm() {
  # Zombie segments of any run (lock-checked by Fast DDS itself), then this
  # run's own leftovers that nothing holds (port files survive shm clean).
  fastdds shm clean >/dev/null 2>&1 || true
  "$HERE/fastdds_shm_cleanup.sh" clean "$SHM_DIR" "$SHM_SNAPSHOT" || true
  rm -f -- "$SHM_SNAPSHOT"
}
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if is_child "$NODE_PID"; then
    kill -TERM -- "-$NODE_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      is_child "$NODE_PID" || break
      sleep 0.5
    done
    if is_child "$NODE_PID"; then
      echo "[launch] node did not stop in 10 s; killing its process group" >&2
      kill -KILL -- "-$NODE_PID" 2>/dev/null || true
    fi
  fi
  wait 2>/dev/null || true
  clean_shm
  echo "[launch] stopped" >&2
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# The node runs in its own session (process group id = its pid), so a terminal
# Ctrl-C reaches only this script, whose cleanup stops the whole group.
# shellcheck disable=SC2086
python -c 'import os, sys; os.setsid(); os.execv(sys.argv[1], sys.argv[1:])' \
  "$(command -v python)" "$HERE/sim2claw_sim_node.py" $NODE_ARGS &
NODE_PID=$!
echo "[launch] simulation node pid $NODE_PID on ROS domain $ROS_DOMAIN_ID (loopback only)" >&2

# A trapped SIGINT/SIGTERM interrupts this wait and runs cleanup.
NODE_STATUS=0
wait "$NODE_PID" || NODE_STATUS=$?
NODE_PID=""  # reaped: its pid may be reused, never signal it again
echo "[launch] simulation node exited with status $NODE_STATUS" >&2
exit "$NODE_STATUS"
