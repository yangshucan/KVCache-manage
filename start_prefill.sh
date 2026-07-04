#!/bin/bash
# ============================================================
# SGLang PD Disaggregation - Prefill Server (Machine P)
# DP=2, TP=1, Mooncake RDMA transfer backend
# ============================================================

set -e

# ---- 可修改配置 ----
MODEL_PATH="Qwen/Qwen3-0.6B"
PREFILL_HOST="192.168.5.113"          # 本机 (Prefill) IP
PREFILL_PORT=30000
BOOTSTRAP_PORT=8998
IB_DEVICES="mlx5_1,mlx5_3"       # 两张 RDMA 网卡共享使用
# 或者每 GPU 独立绑定:
# IB_DEVICES='{"0":"mlx5_0","1":"mlx5_1"}'

TP_SIZE=1
DP_SIZE=2
BASE_GPU_ID=0
# ------------------

# ---- CUDA 12 兼容库 (mooncake 依赖 libcudart.so.12) ----
VENV_DIR="$(dirname "$0")/.venv"
export LD_LIBRARY_PATH="${VENV_DIR}/lib/python3.13/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH}"

# ---- Mooncake / RDMA 环境变量 ----
# 允许 Router 混合路由，解决 bootstrap_room dp_rank 冲突
export SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1
export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=${SGLANG_DISAGGREGATION_THREAD_POOL_SIZE:-8}
export SGLANG_DISAGGREGATION_QUEUE_SIZE=${SGLANG_DISAGGREGATION_QUEUE_SIZE:-4}
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-300}

echo "============================================"
echo " Starting Prefill Server"
echo " Host:      ${PREFILL_HOST}:${PREFILL_PORT}"
echo " Bootstrap: ${BOOTSTRAP_PORT}"
echo " TP=${TP_SIZE}, DP=${DP_SIZE}"
echo " IB:        ${IB_DEVICES}"
echo " HiCache:   enabled (ratio=2, io=direct, layout=page_first_direct)"
echo " Cache Rpt: enabled"
echo "============================================"

python -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --host "${PREFILL_HOST}" \
    --port "${PREFILL_PORT}" \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "${IB_DEVICES}" \
    --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}" \
    --tp-size "${TP_SIZE}" \
    --dp-size "${DP_SIZE}" \
    --base-gpu-id "${BASE_GPU_ID}" \
    --page-size 64 \
    --enable-hierarchical-cache \
    --hicache-ratio 2 \
    --hicache-io-backend direct \
    --hicache-mem-layout page_first_direct \
    --enable-cache-report
