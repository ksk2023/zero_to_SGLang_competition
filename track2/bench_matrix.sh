#!/usr/bin/env bash
# ==============================================================================
# Track 2 (方向二) SGLang bench_serving 标准化压测矩阵脚本
# 用法示例：
#   TAG=baseline MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash track2/bench_matrix.sh
#   TAG=tier2_mtp CONCURRENCIES="1 8 16 32" bash track2/bench_matrix.sh
# ==============================================================================
set -euo pipefail

TAG="${TAG:-baseline}"
HOST="${SGLANG_HOST:-127.0.0.1}"
PORT="${SGLANG_PORT:-30000}"
MODEL_PATH="${MODEL_PATH:-/workspace/models/Qwen4-35B-Q4}"
BACKEND="${BENCH_BACKEND:-sglang}"
DATASET_NAME="${DATASET_NAME:-random}"
INPUT_LEN="${RANDOM_INPUT_LEN:-1024}"
OUTPUT_LEN="${RANDOM_OUTPUT_LEN:-512}"
NUM_PROMPTS_PER_LEVEL="${NUM_PROMPTS:-64}"
CONCURRENCIES="${CONCURRENCIES:-1 8 16 32}"
SEED="${SEED:-42}"
OUT_DIR="${OUT_DIR:-outputs/track2/bench/${TAG}}"

mkdir -p "${OUT_DIR}"

echo "================================================================"
echo "[Track2 Bench] TAG=${TAG}"
echo "  SERVER       : http://${HOST}:${PORT}"
echo "  MODEL        : ${MODEL_PATH}"
echo "  WORKLOAD     : ${DATASET_NAME} (in=${INPUT_LEN}, out=${OUTPUT_LEN}, prompts=${NUM_PROMPTS_PER_LEVEL})"
echo "  CONCURRENCY  : ${CONCURRENCIES}"
echo "  OUT_DIR      : ${OUT_DIR}"
echo "================================================================"

if ! curl -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
  echo "[ERROR] SGLang 服务未就绪: http://${HOST}:${PORT}/health"
  exit 1
fi

for C in ${CONCURRENCIES}; do
  OUT_JSON="${OUT_DIR}/bench_c${C}.jsonl"
  LOG_FILE="${OUT_DIR}/bench_c${C}.log"
  PROMPTS=$(( NUM_PROMPTS_PER_LEVEL < C * 2 ? C * 2 : NUM_PROMPTS_PER_LEVEL ))

  echo ""
  echo ">>> Running bench_serving: concurrency=${C}, num_prompts=${PROMPTS} ..."
  python3 -m sglang.bench_serving \
    --backend "${BACKEND}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --model "${MODEL_PATH}" \
    --dataset-name "${DATASET_NAME}" \
    --random-input-len "${INPUT_LEN}" \
    --random-output-len "${OUTPUT_LEN}" \
    --num-prompts "${PROMPTS}" \
    --max-concurrency "${C}" \
    --request-rate inf \
    --warmup-requests 2 \
    --seed "${SEED}" \
    --flush-cache \
    --output-file "${OUT_JSON}" \
    2>&1 | tee "${LOG_FILE}"
done

echo ""
echo "[Track2 Bench] Completed TAG=${TAG}. Compare runs with:"
echo "  python3 track2/compare_benchmarks.py --bench-root outputs/track2/bench"
