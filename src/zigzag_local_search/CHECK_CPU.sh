#!/usr/bin/env bash
set -euo pipefail
JLS_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JLS_SUITE_DIR="$(cd -- "$JLS_PACKAGE_DIR/.." && pwd)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
exec python3 "$JLS_PACKAGE_DIR/run_local_search.py" --suite-root "$JLS_SUITE_DIR" --phase check "$@"
