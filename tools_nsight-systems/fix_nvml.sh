#!/usr/bin/env bash
# fix_nvml.sh — 修复 nvidia-smi / monitor_usage.py 报
#   "Failed to initialize NVML: Driver/library version mismatch"
#
# 根因：内核驱动是 595.71.05，但用户态库 libnvidia-ml.so.1 被 ldconfig
# 指到了更高的 595.99.02。此脚本把它指回与驱动匹配的 595.71.05。
# 使用时，用nvidia-smi查看驱动版本，确认与GOOD变量一致。
# 用法：bash tools/fix_nvml.sh
set -e

M=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
GOOD=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.595.71.05

if [ ! -f "$GOOD" ]; then
    echo "[错误] 找不到 $GOOD ，请确认该库文件存在" >&2
    exit 1
fi

ln -sf "$GOOD" "$M"
echo "[完成] 软链已指向:"
ls -la "$M"

echo -n "[验证] nvidia-smi: "
if nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits
    echo "OK，monitor_usage.py 现在能正常采集 GPU 利用率了。"
else
    echo "仍失败，请检查驱动/库版本。"
    exit 1
fi
