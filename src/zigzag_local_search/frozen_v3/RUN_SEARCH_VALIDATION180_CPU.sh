#!/usr/bin/env bash
set -euo pipefail
BASELINE_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_SUITE_DIR="$(cd -- "$BASELINE_PACKAGE_DIR/.." && pwd)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
exec python3 "$BASELINE_PACKAGE_DIR/run_validation.py" --suite-root "$BASELINE_SUITE_DIR" --phase search-validation
