#!/bin/bash
# ============================================================
# SGLang PD Disaggregation - Router
# 负责将 prefill 请求路由到 P，decode 请求路由到 D
# ============================================================

set -e

# ---- 可修改配置 ----
PREFILL_URL="http://192.168.5.113:30000"
DECODE_URL="http://192.168.5.112:30001"
ROUTER_HOST="0.0.0.0"
ROUTER_PORT=8000
PREFILL_POLICY="cache_aware"
DECODE_POLICY="cache_aware"
# ------------------

echo "============================================"
echo " Starting Router"
echo " Prefill:   ${PREFILL_URL}"
echo " Decode:    ${DECODE_URL}"
echo " Listen:    ${ROUTER_HOST}:${ROUTER_PORT}"
echo " Policy:    ${PREFILL_POLICY} (prefill) / ${DECODE_POLICY} (decode)"
echo "============================================"

python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill "${PREFILL_URL}" \
    --decode "${DECODE_URL}" \
    --host "${ROUTER_HOST}" \
    --port "${ROUTER_PORT}" \
    --prefill-policy ${PREFILL_POLICY} \
    --decode-policy ${DECODE_POLICY}
