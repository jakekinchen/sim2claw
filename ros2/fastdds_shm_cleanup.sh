#!/usr/bin/env bash
# Remove the Fast DDS shared-memory files one run left behind, and nothing else.
#
# Usage: ros2/fastdds_shm_cleanup.sh snapshot DIR > SNAPSHOT   (before the run)
#        ros2/fastdds_shm_cleanup.sh clean DIR SNAPSHOT         (after it)
#
# DIR is Fast DDS's boost-interprocess directory (/tmp/boost_interprocess).
# `fastdds shm clean` (run first by launch_sim.sh, as launch_moveit.sh does)
# removes zombie segments by their locks but leaves port files behind. `clean`
# then removes a file only when all of these hold:
#   - its name starts with fastdds_ and was not in DIR at the snapshot (it
#     appeared during the run);
#   - it is a regular file owned by the current user (the directory is
#     world-writable, and lsof cannot see other users' processes);
#   - no process lsof can see has it open or mapped. Paths are compared after
#     resolving DIR (macOS lsof reports /tmp/... as /private/tmp/...).
# Without lsof it removes nothing.
set -eo pipefail

usage() { sed -n '2,5p' "$0" >&2; exit 2; }
[ $# -ge 2 ] || usage
ACTION="$1"
DIR="$2"
REAL="$(cd "$DIR" 2>/dev/null && pwd -P)" || exit 0  # no directory: nothing to do

case "$ACTION" in
  snapshot)
    (cd "$REAL" && ls -1A) | LC_ALL=C sort
    ;;
  clean)
    [ $# -eq 3 ] || usage
    SNAPSHOT="$3"
    if ! command -v lsof >/dev/null 2>&1; then
      echo "[shm] lsof missing: left $REAL as it is" >&2
      exit 0
    fi
    candidates=()
    count=0
    while IFS= read -r path; do
      [ -n "$path" ] || continue
      if grep -qxF -- "${path##*/}" "$SNAPSHOT" 2>/dev/null; then
        continue
      fi
      candidates+=("$path")
      count=$((count + 1))
    done < <(find "$REAL" -mindepth 1 -maxdepth 1 -type f -name 'fastdds_*' -user "$(id -u)" | LC_ALL=C sort)
    removed=0
    if [ "$count" -gt 0 ]; then
      held="$(lsof -Fn -- "${candidates[@]}" 2>/dev/null | sed -n 's/^n//p' | LC_ALL=C sort -u || true)"
      for path in "${candidates[@]}"; do
        if printf '%s\n' "$held" | grep -qxF -- "$path"; then
          continue
        fi
        rm -f -- "$path" && removed=$((removed + 1))
      done
    fi
    echo "[shm] removed $removed Fast DDS file(s) this run left in $REAL ($((count - removed)) still in use)" >&2
    ;;
  *)
    usage
    ;;
esac
