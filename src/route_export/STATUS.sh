#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
status_path="$package_dir/../exp_ROUTE_EXPORT_CPU_v1_1/status.json"
if [[ -f "$status_path" ]]; then
    cat -- "$status_path"
else
    printf '%s\n' 'No export status yet. INVENTORY_CPU.sh writes inventory.json; START_EXPORT_CPU.sh starts export.'
fi
