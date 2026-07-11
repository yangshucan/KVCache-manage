#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GPU_ID="${GPU_ID:-0}" PREFILL_PORT="${PREFILL_PORT:-30000}" BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}" \
    exec "${SCRIPT_DIR}/launch_prefill_instance.sh"
