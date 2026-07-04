#!/bin/bash
# ============================================================
# SGLang PD Disaggregation - Decode Server (Machine D)
# DP=2, TP=1, Mooncake RDMA transfer backend
# ============================================================

set -e

# ---- 可修改配置 ----
MODEL_PATH="Qwen/Qwen3-0.6B"
PREFILL_HOST="192.168.5.113"          # Prefill 机器 IP (用于 bootstrap 发现)
PREFILL_PORT=30000
DECODE_HOST="192.168.5.112"           # 本机 (Decode) IP
DECODE_PORT=30001
IB_DEVICES="mlx5_1,mlx5_3"       # 两张 RDMA 网卡共享使用
# 或者每 GPU 独立绑定:
# IB_DEVICES='{"0":"mlx5_0","1":"mlx5_1"}'

TP_SIZE=1
DP_SIZE=2
BASE_GPU_ID=0
# ------------------

# ---- Mooncake / RDMA 环境变量 ----
export SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL=${SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL:-5}
export SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE=${SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE:-2}
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-300}

echo "============================================"
echo " Starting Decode Server"
echo " Host:      ${DECODE_HOST}:${DECODE_PORT}"
echo " Prefill:   ${PREFILL_HOST}:${PREFILL_PORT}"
echo " TP=${TP_SIZE}, DP=${DP_SIZE}"
echo " IB:        ${IB_DEVICES}"
echo " HiCache:   enabled (ratio=2, io=direct, layout=page_first_direct, offload=on)"
echo " Cache Rpt: enabled"
echo "============================================"

python -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --host "${DECODE_HOST}" \
    --port "${DECODE_PORT}" \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "${IB_DEVICES}" \
    --tp-size "${TP_SIZE}" \
    --dp-size "${DP_SIZE}" \
    --base-gpu-id "${BASE_GPU_ID}" \
    --page-size 64 \
    --enable-hierarchical-cache \
    --hicache-ratio 2 \
    --hicache-io-backend direct \
    --hicache-mem-layout page_first_direct \
    --disaggregation-decode-enable-radix-cache \
    --disaggregation-decode-enable-offload-kvcache \
    --enable-cache-report
