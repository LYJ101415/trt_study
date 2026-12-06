#!/usr/bin/env python3
# analyze_latency.py —— 逐帧延迟长尾分析（定位 P99.9 突变的根因）
#
# 用法: python3 analyze_latency.py <latency.csv> [预热阈值ms]
#   输入: Supervisor 落盘的逐帧延迟 CSV（frame_index,latency_ms）
#   输出: 全量/剔除预热后的 P50/P90/P99/P99.9、预热帧数、长尾帧位置
#
# 判断逻辑:
#   · 长尾帧集中在"开头"  → 启动预热（线程启动竞争 + 首个 CUDA kernel 冷启动）
#   · 长尾帧"随机散布"    → 稳态调度/IO/GPU 竞争
#   · 长尾帧"周期性"      → 定时任务/某路周期性资源争抢

import sys

import numpy as np


def pct(v, p):
    return float(np.percentile(v, p))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]
    warm_thresh = float(sys.argv[2]) if len(sys.argv) > 2 else 80.0

    data = np.loadtxt(path, delimiter=",", skiprows=1)
    idx = data[:, 0].astype(int)
    lat = data[:, 1]
    n = len(lat)

    # 预热识别：从第 0 帧起连续超过阈值的帧数
    warm = 0
    while warm < n and lat[warm] > warm_thresh:
        warm += 1
    steady = lat[warm:]

    print(f"文件: {path}  总帧数: {n}")
    print(f"全量     P50={pct(lat,50):.2f}  P90={pct(lat,90):.2f}  P99={pct(lat,99):.2f}  P99.9={pct(lat,99.9):.2f}  max={lat.max():.2f} ms")
    if warm == n:
        print(f"注意: 全部 {n} 帧都超过 {warm_thresh:.0f}ms（稳态整体偏高，不是预热——可能是过载，用更低的阈值或换数据）")
    elif warm:
        print(f"预热帧数≈{warm}（开头连续 >{warm_thresh:.0f}ms）")
        print(f"剔除预热 P50={pct(steady,50):.2f}  P90={pct(steady,90):.2f}  P99={pct(steady,99):.2f}  P99.9={pct(steady,99.9):.2f}  max={steady.max():.2f} ms")
    else:
        print("无预热帧（开头无连续 >阈值 的帧）")

    # 长尾帧位置分析
    p99 = pct(lat, 99)
    tail_idx = idx[lat > p99]
    head = tail_idx[tail_idx < 10]
    print(f"\n>P99({p99:.1f}ms) 的帧数 = {len(tail_idx)}，其中落在前 10 帧内的 = {len(head)}")
    if len(head) / max(len(tail_idx), 1) > 0.5:
        print("结论: 长尾集中在开头 → 启动预热主导（建议剔除前 N 帧再统计 P99）")
    else:
        print("结论: 长尾随机散布 → 稳态竞争主导（建议查 CPU 线程亲和 / IO / GPU 排队）")


if __name__ == "__main__":
    main()
