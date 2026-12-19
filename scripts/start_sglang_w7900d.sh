#!/usr/bin/env bash
# ==============================================================================
# AMD Radeon PRO W7900D (48GB, ROCm, gfx1100) 离线 SGLang 统一启动脚本
# 同时服务：
#   1) 方向二（主攻）：固定镜像自带 Qwen4-35B Q4 的 bench_serving + sgl-eval 推理优化
#   2) 方向一（案例）：SpotGoof-Agent 视频穿帮检测多模态并发负载
#
# 用法示例：
#   # 原始基线（用于方向二 Baseline 与端到端提速对比）
#   OPT_PROFILE=baseline MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash scripts/start_sglang_w7900d.sh
#
#   # Tier 1 调度与显存/Chunked-Prefill 调优
#   OPT_PROFILE=tier1 MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash scripts/start_sglang_w7900d.sh
#
#   # Tier 2 / Full Opt（开启原生 MTP 投机解码 + 调度优化 + 已注入的 gfx1100 MoE Config）
#   OPT_PROFILE=full_opt MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash scripts/start_sglang_w7900d.sh
#
#   # 禁用 RadixAttention（仅用于验证多模态缓存收益对比）
#   DISABLE_RADIX_CACHE=1 bash scripts/start_sglang_w7900d.sh
# ==============================================================================
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/workspace/models/Qwen4-35B-Q4}"
OPT_PROFILE="${OPT_PROFILE:-full_opt}"
HOST="${SGLANG_HOST:-127.0.0.1}"
PORT="${SGLANG_PORT:-30000}"
CONTEXT_LEN="${CONTEXT_LENGTH:-32768}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"
DISABLE_RADIX_CACHE="${DISABLE_RADIX_CACHE:-0}"

# 方向二可微调参数（允许通过环境变量网格搜索覆盖）
MEM_FRACTION="${MEM_FRACTION_STATIC:-0.84}"
CHUNKED_PREFILL="${CHUNKED_PREFILL_SIZE:-4096}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQUESTS:-64}"
SPEC_ALGO="${SPECULATIVE_ALGORITHM:-NEXTN}"
SPEC_STEPS="${SPECULATIVE_NUM_STEPS:-3}"
SPEC_TOPK="${SPECULATIVE_EAGLE_TOPK:-1}"
SPEC_DRAFT_TOKENS="${SPECULATIVE_NUM_DRAFT_TOKENS:-4}"

# 断网离线模式 + RDNA3 gfx1100 标识
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.0}"

if [ ! -e "${MODEL_PATH}" ]; then
  echo "[ERROR] 本地模型目录不存在: ${MODEL_PATH}"
  echo "请先运行 bash track2/check_env_w7900d.sh 确认镜像自带 Qwen4-35B Q4 实际路径，再通过 MODEL_PATH=... 传入。"
  exit 1
fi

EXTRA_ARGS=()

case "${OPT_PROFILE}" in
  baseline)
    MEM_FRACTION="${MEM_FRACTION_STATIC:-0.80}"
    ;;
  tier1)
    EXTRA_ARGS+=(
      --chunked-prefill-size "${CHUNKED_PREFILL}"
      --max-running-requests "${MAX_RUNNING_REQS}"
    )
    ;;
  tier2_mtp|full_opt)
    EXTRA_ARGS+=(
      --chunked-prefill-size "${CHUNKED_PREFILL}"
      --max-running-requests "${MAX_RUNNING_REQS}"
      --speculative-algorithm "${SPEC_ALGO}"
      --speculative-num-steps "${SPEC_STEPS}"
      --speculative-eagle-topk "${SPEC_TOPK}"
      --speculative-num-draft-tokens "${SPEC_DRAFT_TOKENS}"
    )
    ;;
  *)
    echo "[ERROR] 未知 OPT_PROFILE=${OPT_PROFILE}（可选：baseline | tier1 | tier2_mtp | full_opt）"
    exit 1
    ;;
esac

if [ -n "${CHAT_TEMPLATE}" ]; then
  EXTRA_ARGS+=(--chat-template "${CHAT_TEMPLATE}")
fi
if [ "${DISABLE_RADIX_CACHE}" = "1" ]; then
  echo "[INFO] DISABLE_RADIX_CACHE=1 -> 禁用 RadixAttention（仅用于缓存消融对比）"
  EXTRA_ARGS+=(--disable-radix-cache)
fi

echo "================================================================"
echo "[SGLang W7900D] OPT_PROFILE=${OPT_PROFILE}"
echo "  MODEL_PATH       : ${MODEL_PATH}"
echo "  LISTEN           : http://${HOST}:${PORT}/v1"
echo "  MEM_FRACTION     : ${MEM_FRACTION}"
echo "  CONTEXT_LENGTH   : ${CONTEXT_LEN}"
echo "  EXTRA_ARGS       : ${EXTRA_ARGS[*]:-(none)}"
echo "================================================================"

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tp 1 \
  --mem-fraction-static "${MEM_FRACTION}" \
  --context-length "${CONTEXT_LEN}" \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}"
