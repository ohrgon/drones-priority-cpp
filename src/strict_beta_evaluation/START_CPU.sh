#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
suite_root="$(dirname -- "$package_dir")"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
exec python3 "$package_dir/run_beta_cpu_eval.py" --suite-root "$suite_root" "$@"
