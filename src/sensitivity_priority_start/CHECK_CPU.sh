#!/usr/bin/env bash
set -euo pipefail
pkg_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
python3 -B "$pkg_dir/run_queue.py" integrity --suite-root "$pkg_dir/.."
exec python3 -B "$pkg_dir/check_inputs.py" --suite-root "$pkg_dir/.." "$@"
