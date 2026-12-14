#!/usr/bin/env bash
set -euo pipefail
MASK_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
MASK_SUITE_ROOT="$(dirname -- "$MASK_PACKAGE_DIR")"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec python3 -B "$MASK_PACKAGE_DIR/run_mask_only.py" --check --suite-root "$MASK_SUITE_ROOT"
