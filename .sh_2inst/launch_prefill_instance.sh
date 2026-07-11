#!/usr/bin/env bash
# Launch one prefill endpoint on one visible GPU.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B}"
PREFILL_HOST="${PREFILL_HOST:-192.168.5.113}"
PREFILL_PORT="${PREFILL_PORT:?PREFILL_PORT is required}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:?BOOTSTRAP_PORT is required}"
GPU_ID="${GPU_ID:?GPU_ID is required}"
IB_DEVICES="${IB_DEVICES:-mlx5_1,mlx5_3}"

TP_SIZE="${TP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-1}"
BASE_GPU_ID="${BASE_GPU_ID:-0}"
HICACHE_RATIO="${HICACHE_RATIO:-2}"
HICACHE_IO_BACKEND="${HICACHE_IO_BACKEND:-direct}"
HICACHE_MEM_LAYOUT="${HICACHE_MEM_LAYOUT:-page_first_direct}"
ENABLE_HICACHE="${ENABLE_HICACHE:-1}"
ENABLE_CACHE_REPORT="${ENABLE_CACHE_REPORT:-1}"
SKIP_SERVER_WARMUP="${SKIP_SERVER_WARMUP:-0}"

VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "ERROR: Python venv not found: ${VENV_DIR}" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
PYTHON="${VENV_DIR}/bin/python"

SITE_PACKAGES="$("${PYTHON}" -c 'import site; print(site.getsitepackages()[0])')"
NVIDIA_LIBS="$(find "${SITE_PACKAGES}/nvidia" -path '*/lib' -type d 2>/dev/null | paste -sd: -)"
TORCH_LIB="${SITE_PACKAGES}/torch/lib"
export LD_LIBRARY_PATH="${NVIDIA_LIBS}${NVIDIA_LIBS:+:}${TORCH_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK="${SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK:-1}"
export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE="${SGLANG_DISAGGREGATION_THREAD_POOL_SIZE:-8}"
export SGLANG_DISAGGREGATION_QUEUE_SIZE="${SGLANG_DISAGGREGATION_QUEUE_SIZE:-4}"
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-300}"
export SGLANG_USE_MODELSCOPE="${SGLANG_USE_MODELSCOPE:-true}"

KV_FOOTPRINT_LOG_DIR="${SCRIPT_DIR}/kv-footprint-log/prefill_${PREFILL_PORT}"
mkdir -p "${KV_FOOTPRINT_LOG_DIR}"
export KV_FOOTPRINT_JSONL_DIR="${KV_FOOTPRINT_LOG_DIR}"
export KV_FOOTPRINT_EVENT_STREAM_DIR="${KV_FOOTPRINT_LOG_DIR}"
export KV_FOOTPRINT_EVENT_STREAM_FLUSH_MS="${KV_FOOTPRINT_EVENT_STREAM_FLUSH_MS:-50}"
export KV_FOOTPRINT_EXPORTERS="${KV_FOOTPRINT_EXPORTERS:-event_stream,jsonl}"

port_in_use() {
    local port="$1"
    ss -ltn "sport = :${port}" 2>/dev/null | awk 'NR > 1 { found = 1 } END { exit found ? 0 : 1 }'
}

if port_in_use "${PREFILL_PORT}"; then
    echo "ERROR: PREFILL_PORT ${PREFILL_PORT} is already in use." >&2
    exit 1
fi

if port_in_use "${BOOTSTRAP_PORT}"; then
    echo "ERROR: BOOTSTRAP_PORT ${BOOTSTRAP_PORT} is already in use." >&2
    exit 1
fi

echo "============================================"
echo " Starting Prefill Instance"
echo " Host:      ${PREFILL_HOST}:${PREFILL_PORT}"
echo " Bootstrap: ${BOOTSTRAP_PORT}"
echo " GPU:       physical ${GPU_ID}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo " TP=${TP_SIZE}, DP=${DP_SIZE}, base_gpu_id=${BASE_GPU_ID}"
echo " IB:        ${IB_DEVICES}"
echo " HiCache:   ${ENABLE_HICACHE} (ratio=${HICACHE_RATIO}, io=${HICACHE_IO_BACKEND}, layout=${HICACHE_MEM_LAYOUT})"
echo " Cache Rpt: ${ENABLE_CACHE_REPORT}"
echo "============================================"

CMD=(
    "${PYTHON}" -m sglang.launch_server
    --model-path "${MODEL_PATH}"
    --host "${PREFILL_HOST}"
    --port "${PREFILL_PORT}"
    --disaggregation-mode prefill
    --disaggregation-transfer-backend mooncake
    --disaggregation-ib-device "${IB_DEVICES}"
    --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}"
    --tp-size "${TP_SIZE}"
    --dp-size "${DP_SIZE}"
    --base-gpu-id "${BASE_GPU_ID}"
    --page-size 64
)

if [[ "${ENABLE_HICACHE}" == "1" ]]; then
    CMD+=(
        --enable-hierarchical-cache
        --hicache-ratio "${HICACHE_RATIO}"
        --hicache-io-backend "${HICACHE_IO_BACKEND}"
        --hicache-mem-layout "${HICACHE_MEM_LAYOUT}"
    )
fi

if [[ "${ENABLE_CACHE_REPORT}" == "1" ]]; then
    CMD+=(--enable-cache-report)
fi

if [[ "${SKIP_SERVER_WARMUP}" == "1" ]]; then
    CMD+=(--skip-server-warmup)
fi

if [[ -n "${EXTRA_SGLANG_ARGS:-}" ]]; then
    read -r -a EXTRA_ARGS <<< "${EXTRA_SGLANG_ARGS}"
    CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
