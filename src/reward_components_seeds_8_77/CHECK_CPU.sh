#!/usr/bin/env bash
set -euo pipefail
TASK_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec python "$TASK_PACKAGE_DIR/run_table19_gpu23.py" --suite-root "$(dirname -- "$TASK_PACKAGE_DIR")" --check
