#!/usr/bin/env bash
set -euo pipefail
MASK_PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec python3 -B "$MASK_PACKAGE_DIR/show_status.py"
