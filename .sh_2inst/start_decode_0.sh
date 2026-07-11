#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GPU_ID="${GPU_ID:-0}" DECODE_PORT="${DECODE_PORT:-30001}" \
    exec "${SCRIPT_DIR}/launch_decode_instance.sh"
