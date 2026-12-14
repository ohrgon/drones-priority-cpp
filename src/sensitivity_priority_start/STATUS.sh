#!/usr/bin/env bash
set -euo pipefail
pkg="$(cd -- "$(dirname -- "$0")" && pwd)"
exec python3 -B "$pkg/run_queue.py" status "$@"
