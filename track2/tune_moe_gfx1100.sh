#!/usr/bin/env bash
# ==============================================================================
# Track 2 (方向二) Tier 3 核心脚本：针对 AMD W7900D (gfx1100, Wave32)
# 自动搜索 Qwen4-35B-A3B Q4 的最优 Triton fused_moe 配置（数学无损、0 掉点）
# ==============================================================================
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/workspace/models/Qwen4-35B-Q4}"
SGLANG_REPO="${SGLANG_REPO:-}"
SAVE_DIR="${SAVE_DIR:-track2/tuned_configs}"
DTYPE="${DTYPE:-int4_w4a16}"
BATCH_SIZES="${BATCH_SIZES:-1,2,4,8,16,32,64,128,256,512}"

mkdir -p "${SAVE_DIR}"

if [ -z "${SGLANG_REPO}" ]; then
  SGLANG_REPO="$(python3 -c 'import sglang, pathlib; print(pathlib.Path(sglang.__file__).resolve().parents[2])' 2>/dev/null || true)"
fi

TUNE_SCRIPT=""
for cand in \
  "${SGLANG_REPO}/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py" \
  "/sgl-workspace/sglang/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py" \
  "/workspace/sglang/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py"; do
  if [ -f "${cand}" ]; then
    TUNE_SCRIPT="${cand}"
    break
  fi
done

if [ -z "${TUNE_SCRIPT}" ]; then
  echo "[WARN] 未自动找到 tuning_fused_moe_triton.py，请通过 SGLANG_REPO=/path/to/sglang 指定源码根目录。"
  echo "示例：SGLANG_REPO=/workspace/sglang MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash track2/tune_moe_gfx1100.sh"
  exit 1
fi

echo "================================================================"
echo "[Track2 Tier3] Tuning Triton fused_moe for AMD W7900D (gfx1100)"
echo "  MODEL_PATH  : ${MODEL_PATH}"
echo "  TUNE_SCRIPT : ${TUNE_SCRIPT}"
echo "  DTYPE       : ${DTYPE}"
echo "  SAVE_DIR    : ${SAVE_DIR}"
echo "================================================================"

export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.0}"

python3 "${TUNE_SCRIPT}" \
  --model "${MODEL_PATH}" \
  --tp-size 1 \
  --dtype "${DTYPE}" \
  --tune \
  --batch-size "${BATCH_SIZES}" \
  --save-dir "${SAVE_DIR}"

echo "[Track2 Tier3] Done! 请将 ${SAVE_DIR} 中生成的 JSON 配置复制到 SGLang fused_moe/configs 目录并写入 Dockerfile。"
