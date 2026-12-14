#!/usr/bin/env bash
# Run inside the original activated Python/conda environment.
set -euo pipefail
DRONES_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRONES_ROOT="${1:-<ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2}"
DRONES_PYTHON="${DRONES_PYTHON:-python3}"
DRONES_LOG_DIR="$DRONES_ROOT/exp_MASKS_MATCHED_console"
if [[ ! -d "$DRONES_ROOT" ]]; then
  printf 'Original server directory is missing: %s\n' "$DRONES_ROOT" >&2
  exit 1
fi
if [[ -L "$DRONES_LOG_DIR" ]]; then
  printf 'Refusing a symlink log directory: %s\n' "$DRONES_LOG_DIR" >&2
  exit 1
fi
mkdir -p -- "$DRONES_LOG_DIR"
DRONES_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
DRONES_LOG="$DRONES_LOG_DIR/console_$DRONES_STAMP.log"
# Preflight runs first inside --phase all. Training is blocked unless all six
# job preflights pass. No pip/conda installation or environment change occurs.
nohup "$DRONES_PYTHON" -u "$DRONES_PACKAGE_DIR/run_controls_gpu23.py" \
  --root "$DRONES_ROOT" --gpus 2 3 --phase all \
  > "$DRONES_LOG" 2>&1 < /dev/null &
DRONES_PID=$!
printf '%s\n' "$DRONES_PID" > "$DRONES_LOG_DIR/pid_$DRONES_STAMP.txt"
printf 'Started launcher PID: %s\nPhysical GPUs: 2, 3\nConsole: %s\n' "$DRONES_PID" "$DRONES_LOG"
printf 'Inspect progress: tail -f %q\n' "$DRONES_LOG"
printf 'After a job finishes, upload: %s/exp_MASKS_MATCHED_40M_seed8_42_77_gpu23_v1/NEXT_UPLOAD.zip\n' "$DRONES_ROOT"
printf 'The launcher checks dependencies and all 900 Train arrays before any learning.\n'
printf 'If it reports [STOP] or [FAILED], preserve the log and output directory.\n'
