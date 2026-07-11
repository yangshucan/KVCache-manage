#!/usr/bin/env bash
# Run this on 113.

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

echo "Starting prefill-0 on GPU0, port 30000"
nohup "${SCRIPT_DIR}/start_prefill_0.sh" > "${LOG_DIR}/prefill_30000.log" 2>&1 &
echo "prefill-0 pid=$!"

echo "Starting prefill-1 on GPU1, port 30004"
nohup "${SCRIPT_DIR}/start_prefill_1.sh" > "${LOG_DIR}/prefill_30004.log" 2>&1 &
echo "prefill-1 pid=$!"

wait_endpoint "prefill-0" "http://192.168.5.113:30000"
wait_endpoint "prefill-1" "http://192.168.5.113:30004"

echo "Logs: ${LOG_DIR}/prefill_30000.log, ${LOG_DIR}/prefill_30004.log"
