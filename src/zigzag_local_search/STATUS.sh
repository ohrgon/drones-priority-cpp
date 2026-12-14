#!/usr/bin/env bash
set -euo pipefail
JLS_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cat "$JLS_PACKAGE_DIR/../exp_LOCAL_SEARCH_CPU_v2_1/auto_status.json"
