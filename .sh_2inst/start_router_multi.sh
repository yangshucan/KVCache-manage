#!/usr/bin/env bash
# Run this on 112 after both prefill and decode endpoints are ready.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

PREFILL_URL_0="${PREFILL_URL_0:-http://192.168.5.113:30000}"
PREFILL_URL_1="${PREFILL_URL_1:-http://192.168.5.113:30004}"
PREFILL_BOOTSTRAP_0="${PREFILL_BOOTSTRAP_0:-8998}"
PREFILL_BOOTSTRAP_1="${PREFILL_BOOTSTRAP_1:-8999}"

DECODE_URL_0="${DECODE_URL_0:-http://192.168.5.112:30001}"
DECODE_URL_1="${DECODE_URL_1:-http://192.168.5.112:30003}"

ROUTER_HOST="${ROUTER_HOST:-0.0.0.0}"
ROUTER_PORT="${ROUTER_PORT:-8000}"
PREFILL_POLICY="${PREFILL_POLICY:-cache_aware}"
DECODE_POLICY="${DECODE_POLICY:-cache_aware}"

VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "ERROR: Python venv not found: ${VENV_DIR}" >&2
    exit 1
fi

PYTHON="${VENV_DIR}/bin/python"

port_in_use() {
    local port="$1"
    ss -ltn "sport = :${port}" 2>/dev/null | awk 'NR > 1 { found = 1 } END { exit found ? 0 : 1 }'
}

if port_in_use "${ROUTER_PORT}"; then
    echo "ERROR: ROUTER_PORT ${ROUTER_PORT} is already in use." >&2
    exit 1
fi

echo "============================================"
echo " Starting Multi-Endpoint Router"
echo " Prefill:   ${PREFILL_URL_0} bootstrap=${PREFILL_BOOTSTRAP_0}"
echo " Prefill:   ${PREFILL_URL_1} bootstrap=${PREFILL_BOOTSTRAP_1}"
echo " Decode:    ${DECODE_URL_0}"
echo " Decode:    ${DECODE_URL_1}"
echo " Listen:    ${ROUTER_HOST}:${ROUTER_PORT}"
echo " Policy:    ${PREFILL_POLICY} (prefill) / ${DECODE_POLICY} (decode)"
echo "============================================"

CMD=(
    "${PYTHON}" -m sglang_router.launch_router
    --pd-disaggregation
    --prefill "${PREFILL_URL_0}" "${PREFILL_BOOTSTRAP_0}"
    --prefill "${PREFILL_URL_1}" "${PREFILL_BOOTSTRAP_1}"
    --decode "${DECODE_URL_0}"
    --decode "${DECODE_URL_1}"
    --host "${ROUTER_HOST}"
    --port "${ROUTER_PORT}"
    --prefill-policy "${PREFILL_POLICY}"
    --decode-policy "${DECODE_POLICY}"
)

if [[ -n "${EXTRA_ROUTER_ARGS:-}" ]]; then
    read -r -a EXTRA_ARGS <<< "${EXTRA_ROUTER_ARGS}"
    CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
