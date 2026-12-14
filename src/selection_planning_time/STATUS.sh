#!/usr/bin/env bash
set -euo pipefail
TASK_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python "$TASK_PACKAGE_DIR/timing.py" status --suite-root "$(dirname -- "$TASK_PACKAGE_DIR")"
