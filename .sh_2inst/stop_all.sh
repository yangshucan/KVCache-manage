#!/usr/bin/env bash
# Stop the local PD-disaggregation services used by .sh_2inst.
#
# Default ports:
#   prefill: 30000, 30004
#   decode:  30001, 30003
#   router:  8000
#
# Override if needed:
#   STOP_PORTS="30001 30003 8000" ./stop_all.sh

set -euo pipefail

PORTS="${STOP_PORTS:-30000 30004 30001 30003 8000}"
USER_NAME="$(id -un)"

echo "============================================"
echo " Stop local PD services"
echo " Host:  $(hostname)"
echo " User:  ${USER_NAME}"
echo " Ports: ${PORTS}"
echo "============================================"

port_pids() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltnp "sport = :${port}" 2>/dev/null \
            | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' \
            | sort -u
    fi
}

kill_pid_gracefully() {
    local pid="$1"
    if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
        return 0
    fi

    local owner
    owner="$(ps -o user= -p "${pid}" 2>/dev/null | awk '{print $1}')"
    if [[ "${owner}" != "${USER_NAME}" ]]; then
        echo "[skip] pid=${pid} owner=${owner:-unknown} is not ${USER_NAME}"
        return 0
    fi

    local cmd
    cmd="$(ps -o cmd= -p "${pid}" 2>/dev/null || true)"
    echo "[stop] pid=${pid} ${cmd}"
    kill "${pid}" 2>/dev/null || true
}

kill_pid_forcefully_if_alive() {
    local pid="$1"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
        echo "[kill -9] pid=${pid}"
        kill -9 "${pid}" 2>/dev/null || true
    fi
}

echo
echo "[before] listening ports"
if command -v ss >/dev/null 2>&1; then
    for port in ${PORTS}; do
        ss -ltnp "sport = :${port}" 2>/dev/null | awk 'NR > 1 {print}'
    done
fi

declare -a pids=()
for port in ${PORTS}; do
    mapfile -t found < <(port_pids "${port}" || true)
    if [[ "${#found[@]}" -eq 0 ]]; then
        echo "[free] port ${port}"
        continue
    fi
    echo "[port] ${port}: ${found[*]}"
    pids+=("${found[@]}")
done

if [[ "${#pids[@]}" -gt 0 ]]; then
    mapfile -t unique_pids < <(printf "%s\n" "${pids[@]}" | sort -u)
    for pid in "${unique_pids[@]}"; do
        kill_pid_gracefully "${pid}"
    done

    sleep 3

    for pid in "${unique_pids[@]}"; do
        kill_pid_forcefully_if_alive "${pid}"
    done
fi

# Clean up common SGLang child processes if they were left behind after the
# listening parent was killed. These names are specific to this serving stack.
echo
echo "[cleanup] residual sglang/router child processes"
mapfile -t residual < <(
    ps -u "${USER_NAME}" -o pid=,cmd= \
        | awk '/sglang::scheduler|sglang::detokenizer|sglang::router/ {print $1}' \
        | sort -u
)
if [[ "${#residual[@]}" -eq 0 ]]; then
    echo "[cleanup] none"
else
    for pid in "${residual[@]}"; do
        kill_pid_gracefully "${pid}"
    done
    sleep 2
    for pid in "${residual[@]}"; do
        kill_pid_forcefully_if_alive "${pid}"
    done
fi

echo
echo "[after] listening ports"
left=0
if command -v ss >/dev/null 2>&1; then
    for port in ${PORTS}; do
        if ss -ltnp "sport = :${port}" 2>/dev/null | awk 'NR > 1 {found = 1} END {exit found ? 0 : 1}'; then
            ss -ltnp "sport = :${port}" 2>/dev/null | awk 'NR > 1 {print}'
            left=1
        else
            echo "[free] port ${port}"
        fi
    done
fi

if [[ "${left}" -eq 0 ]]; then
    echo
    echo "Done: target service ports are free."
else
    echo
    echo "Warning: some target ports are still occupied."
    exit 1
fi
