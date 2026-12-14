#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUITE_DIR="$(cd -- "$PACKAGE_DIR/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec python3 "$PACKAGE_DIR/run_b124_gpu23.py" --suite-root "$SUITE_DIR" --upgrade-v1 "$@"
