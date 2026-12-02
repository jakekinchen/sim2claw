#!/usr/bin/env bash
# Build Kinex's custom_interfaces (the world device's Now/Wait services) for the
# sim2claw simulation node, with colcon in the pixi `sim` environment.
#
# Usage: ros2/build_kinex_interfaces.sh [--force]
#
# Source: the installed Kinex package's assets/ros/custom_interfaces
# (SIM2CLAW_KINEX_CORE, default ~/.local/share/kinex/install/node_modules/@kinex/core).
# The sources are copied first, so nothing is written into the Kinex install.
# Output (git-ignored): ros2/generated/kinex_interfaces/{src,build,install,log};
# source install/local_setup.bash after activating the pixi `sim` environment.
# The build links against that environment, so it is redone whenever the
# sources or ros2/pixi.lock change (SHA-256 stamp), or with --force.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

CORE="${SIM2CLAW_KINEX_CORE:-$HOME/.local/share/kinex/install/node_modules/@kinex/core}"
SRC="$CORE/assets/ros/custom_interfaces"
OUT="$HERE/generated/kinex_interfaces"
if [ ! -f "$SRC/package.xml" ]; then
  echo "[interfaces] Kinex custom_interfaces not found at $SRC" >&2
  exit 3
fi
if [ ! -d "$HERE/.pixi/envs/sim" ]; then
  echo "[interfaces] pixi sim environment missing: run 'pixi install -e sim' in $HERE" >&2
  exit 3
fi

# One build at a time: a second launcher waits instead of deleting the tree
# the first one is building (a lock left by a killed build must be removed by
# hand once no build runs).
mkdir -p "$HERE/generated"
LOCK="$HERE/generated/kinex_interfaces.lock"
locked=0
for _ in $(seq 1 240); do
  if mkdir "$LOCK" 2>/dev/null; then locked=1; break; fi
  sleep 0.5
done
if [ "$locked" != 1 ]; then
  echo "[interfaces] $LOCK held for 120 s; remove it if no build is running" >&2
  exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

DIGEST="$(
  {
    (cd "$SRC" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do shasum -a 256 "$f"; done)
    shasum -a 256 "$HERE/pixi.lock" | cut -d' ' -f1
  } | shasum -a 256 | cut -d' ' -f1
)"
if [ "$FORCE" = 0 ] && [ -f "$OUT/install/local_setup.bash" ] \
  && [ "$(cat "$OUT/stamp" 2>/dev/null)" = "$DIGEST" ]; then
  echo "[interfaces] up to date in $OUT/install" >&2
  exit 0
fi

rm -rf "$OUT"
mkdir -p "$OUT/src"
cp -R "$SRC" "$OUT/src/custom_interfaces"
echo "[interfaces] building custom_interfaces from $SRC into $OUT/install" >&2
if ! (cd "$OUT" && pixi run --manifest-path "$HERE/pixi.toml" -e sim \
  colcon build --base-paths src --build-base build --install-base install \
  --cmake-args -G Ninja -DBUILD_TESTING=OFF >"$OUT/build.log" 2>&1); then
  tail -n 40 "$OUT/build.log" >&2
  echo "[interfaces] build failed; full log in $OUT/build.log" >&2
  exit 1
fi
printf '%s\n' "$DIGEST" > "$OUT/stamp"
echo "[interfaces] built (log: $OUT/build.log)" >&2
