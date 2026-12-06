#!/usr/bin/env bash
# max_streams_test.sh —— 最大接入路数定量测试（加源实测找实时临界点）
#
# 用法: bash max_streams_test.sh <视频URL> <源帧率fps> [最大测试路数]
#   例: bash /root/my_FILE/all_gpu_video_v4/P99分析/max_streams_test.sh /root/autodl-tmp/Data_DeepPCB_YOLO/test.mp4 60 3
#
# 判据: 某一路的吞吐 >= 源帧率(fps)，才算"实时不丢帧"（跟得上流的原生帧率，
#       否则实时流会积压 → 丢帧）。
# 方法: 路数从 1 递增，记录"每路最小吞吐"和"总吞吐"：
#   · 总吞吐随路数不再线性增长 = 达到设备饱和吞吐（共享瓶颈，GPU 或 CPU）；
#   · 每路最小吞吐跌破 fps = 实时临界点，再往上加路就会积压丢帧。

set -e

URL="${1:?用法: $0 <视频URL> <源帧率fps> [最大路数]}"
FPS="${2:?用法: $0 <视频URL> <源帧率fps> [最大路数]}"
MAXN="${3:-8}"

cd "$(dirname "$0")/.."

echo "目标: 每路吞吐 >= ${FPS} img/s 才算实时不丢帧（源帧率 ${FPS}fps）"
echo "--------------------------------------------------------------"
printf "%-4s | %-12s | %-8s | %s\n" "N路" "每路min吞吐" "总吞吐" "实时?"
for N in $(seq 1 "$MAXN"); do
  SRC=""
  for i in $(seq 1 "$N"); do
    [ -n "$SRC" ] && SRC="$SRC,"
    SRC="$SRC$URL"
  done
  OUT=$(timeout $((40 + N * 8)) ./image_infer --config config.ini --sources "$SRC" 2>&1 \
        | grep "完成: 推理" | grep -oE "吞吐 [0-9.]+ img/s" | grep -oE "[0-9.]+")
  MIN=$(echo "$OUT" | sort -n | head -1)
  SUM=$(echo "$OUT" | awk '{s+=$1} END{printf "%.0f", s}')
  RT=$(echo "$MIN" | awk -v f="$FPS" '{print ($1 >= f) ? "是" : "否"}')
  printf "%-4s | %-12s | %-8s | %s\n" "$N" "$MIN" "$SUM" "$RT"
done
