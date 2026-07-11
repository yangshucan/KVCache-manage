#!/usr/bin/env bash
# Run this on 112.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
READY_TIMEOUT_SECONDS="${READY_TIMEOUT_SECONDS:-180}"
mkdir -p "${LOG_DIR}"

wait_endpoint() {
    local name="$1"
    local url="$2"
    local start now
    start="$(date +%s)"
    echo "Waiting for ${name}: ${url}/model_info"
    while true; do
        if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 2 "${url}/model_info" >/dev/null 2>&1; then
            echo "${name} is ready"
            return 0
        fi

        now="$(date +%s)"
        if (( now - start >= READY_TIMEOUT_SECONDS )); then
            echo "ERROR: timeout waiting for ${name}" >&2
            return 1
        fi
        sleep 5
    done
}

echo "Starting decode-0 on GPU0, port 30001"
nohup "${SCRIPT_DIR}/start_decode_0.sh" > "${LOG_DIR}/decode_30001.log" 2>&1 &
echo "decode-0 pid=$!"

echo "Starting decode-1 on GPU1, port 30003"
nohup "${SCRIPT_DIR}/start_decode_1.sh" > "${LOG_DIR}/decode_30003.log" 2>&1 &
echo "decode-1 pid=$!"

wait_endpoint "decode-0" "http://192.168.5.112:30001"
wait_endpoint "decode-1" "http://192.168.5.112:30003"

echo "Logs: ${LOG_DIR}/decode_30001.log, ${LOG_DIR}/decode_30003.log"
