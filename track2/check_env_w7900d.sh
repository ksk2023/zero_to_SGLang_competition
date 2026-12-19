#!/usr/bin/env bash
# ==============================================================================
# Track 2 (方向二) Day 1 上机 1 分钟环境体检脚本（AMD Radeon PRO W7900D / ROCm）
# 自动采集：GPU 型号 / gfx1100 / ROCm & PyTorch 版本 / SGLang 源码路径 /
#          自带 Qwen4-35B Q4 权重路径 / sgl-eval 位置，落盘供调优与 Dockerfile 使用
# ==============================================================================
set -euo pipefail

OUT_DIR="${OUT_DIR:-outputs/track2}"
mkdir -p "${OUT_DIR}"
SNAP="${OUT_DIR}/env_snapshot.txt"

{
  echo "==================== Track 2 W7900D Env Snapshot ===================="
  date -Iseconds
  echo ""
  echo "--- 1. GPU & ROCm ---"
  amd-smi 2>&1 || rocm-smi 2>&1 || nvidia-smi 2>&1 || echo "No GPU SMI found"
  rocminfo 2>&1 | grep -E "Name:|Marketing Name:|Wavefront Size:|LDS|Max Clock" | head -n 20 || true
  echo ""
  echo "--- 2. Disk & Memory ---"
  free -h || true
  df -h / /workspace 2>/dev/null || df -h .
  echo ""
  echo "--- 3. Python / PyTorch / Triton / SGLang ---"
  python3 -c "
import sys
print('Python:', sys.version.split()[0])
for mod in ['torch', 'triton', 'sglang', 'sgl_kernel', 'xgrammar']:
    try:
        m = __import__(mod)
        print(f'{mod}: {getattr(m, \"__version__\", \"installed\")} @ {getattr(m, \"__file__\", \"\")}')
    except Exception as e:
        print(f'{mod}: NOT FOUND ({e})')
try:
    import torch
    print('torch.cuda.is_available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('device_name:', torch.cuda.get_device_name(0))
        print('hip_version:', getattr(torch.version, 'hip', None))
        print('vram_gb:', round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2))
except Exception as e:
    print('torch check error:', e)
"
  echo ""
  echo "--- 4. Locate Preloaded Qwen4-35B Q4 & sgl-eval ---"
  find /workspace /models /root /data -maxdepth 3 -iname "*qwen*" 2>/dev/null | head -n 30 || true
  which sgl-eval 2>&1 || find / -maxdepth 4 -iname "*sgl-eval*" 2>/dev/null | head -n 10 || true
  echo ""
  echo "--- 5. Reminder: Record Base Image Digest ---"
  echo "请在宿主机或平台镜像信息页记录基础镜像精确 digest，填入 track2/Dockerfile.template："
  echo "  docker inspect --format='{{index .RepoDigests 0}}' <BASE_IMAGE>"
} | tee "${SNAP}"

echo "[Track2] Snapshot saved to ${SNAP}"
