#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "$package_dir/run_replication.py" --suite-root "${1:-$(dirname "$package_dir")}" --status
