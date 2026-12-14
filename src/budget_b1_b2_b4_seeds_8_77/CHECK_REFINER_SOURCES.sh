#!/usr/bin/env bash
set -eu
b124_refiner_check_package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec "${B124_PYTHON:-python3}" -B "${b124_refiner_check_package}/check_refiner_sources.py" "$@"
