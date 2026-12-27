#!/usr/bin/env bash
# Runs one heavy command at a time on this machine, across all sessions and clones of the project.
#   heavy.sh [--need MB] <command> [args...]
# Use it for anything that loads TensorFlow, PyTorch, MediaPipe or a whole video. The machine has 7 GB of
# memory and one pipeline run on an 8-second clip peaked at 2.4 GB: two at once can take the desktop down.
# Waits up to an hour for the lock and five minutes for memory, then gives up with exit code 75.
set -uo pipefail
need=3000
if [[ ${1:-} == --need ]]; then need=$2; shift 2; fi
(($#)) || { echo "usage: heavy.sh [--need MB] <command> [args...]" >&2; exit 2; }

exec 9>"${XDG_RUNTIME_DIR:-/tmp}/guitar-tab-heavy.lock"
if ! flock -n 9; then
  echo "heavy.sh: another heavy job is running; waiting for it" >&2
  flock -w 3600 9 || { echo "heavy.sh: still busy after an hour, not started" >&2; exit 75; }
fi
free_mb() { awk '/^MemAvailable/ { print int($2 / 1024) }' /proc/meminfo; }
for ((i = 0; i < 60; i++)); do
  (($(free_mb) >= need)) && exec "$@" # the command keeps the lock (fd 9) until it ends
  ((i == 0)) && echo "heavy.sh: $(free_mb) MB free, $need MB wanted; waiting" >&2
  sleep 5
done
echo "heavy.sh: only $(free_mb) MB free, $need MB wanted; not started" >&2
exit 75
