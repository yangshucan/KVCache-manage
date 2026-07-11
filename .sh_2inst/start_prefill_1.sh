#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GPU_ID="${GPU_ID:-1}" PREFILL_PORT="${PREFILL_PORT:-30004}" BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8999}" \
    exec "${SCRIPT_DIR}/launch_prefill_instance.sh"
