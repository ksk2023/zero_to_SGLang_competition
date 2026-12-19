#!/usr/bin/env bash
# ==============================================================================
# SpotGoof-Agent: 1.16 离线验收 & 1.17 路演 断网一键启动脚本
# 功能：
#   1) 后台拉起本地离线 SGLang VLM 推理服务并等待 /health 就绪
#   2) 启动零外网依赖的离线 Web 穿帮质检台（默认端口 7860）
#
# 快速干跑（无大卡演示 Web 交互时）：
#   DEMO_MOCK=1 bash scripts/start_offline_all.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

SGLANG_HOST="${SGLANG_HOST:-127.0.0.1}"
SGLANG_PORT="${SGLANG_PORT:-30000}"
WEB_PORT="${WEB_PORT:-7860}"
DEMO_MOCK="${DEMO_MOCK:-0}"
CONFIG_PATH="${CONFIG_PATH:-configs/model_sglang_w7900d.yaml}"
LOG_DIR="${REPO_ROOT}/outputs/logs"
mkdir -p "${LOG_DIR}"

SGLANG_PID=""
cleanup() {
  if [ -n "${SGLANG_PID}" ] && kill -0 "${SGLANG_PID}" 2>/dev/null; then
    echo "[SpotGoof] Stopping SGLang server (PID=${SGLANG_PID})..."
    kill "${SGLANG_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [ "${DEMO_MOCK}" != "1" ]; then
  if curl -fsS "http://${SGLANG_HOST}:${SGLANG_PORT}/health" >/dev/null 2>&1; then
    echo "[SpotGoof] Detected running SGLang server at http://${SGLANG_HOST}:${SGLANG_PORT}"
  else
    echo "[SpotGoof] Starting offline SGLang server..."
    bash "${SCRIPT_DIR}/start_sglang_w7900d.sh" > "${LOG_DIR}/sglang_server.log" 2>&1 &
    SGLANG_PID=$!

    echo "[SpotGoof] Waiting for SGLang /health (log: ${LOG_DIR}/sglang_server.log)..."
    READY=0
    for i in $(seq 1 180); do
      if curl -fsS "http://${SGLANG_HOST}:${SGLANG_PORT}/health" >/dev/null 2>&1; then
        READY=1
        echo "[SpotGoof] SGLang server is READY after ${i}s!"
        break
      fi
      if ! kill -0 "${SGLANG_PID}" 2>/dev/null; then
        echo "[ERROR] SGLang server exited unexpectedly. Last 40 lines of log:"
        tail -n 40 "${LOG_DIR}/sglang_server.log" || true
        exit 1
      fi
      sleep 1
    done
    if [ "${READY}" != "1" ]; then
      echo "[ERROR] SGLang server timed out waiting for /health."
      exit 1
    fi
  fi
  DEMO_ARGS=(--config "${CONFIG_PATH}" --port "${WEB_PORT}")
else
  echo "[SpotGoof] DEMO_MOCK=1 -> 跳过 SGLang 服务拉起，使用本地 Mock 模式启动离线质检台"
  DEMO_ARGS=(--config configs/model_local_dev.yaml --port "${WEB_PORT}" --mock)
fi

echo "[SpotGoof] Starting Offline Web QC Console on http://127.0.0.1:${WEB_PORT}"
python3 -m spotgoof.app_demo "${DEMO_ARGS[@]}"
