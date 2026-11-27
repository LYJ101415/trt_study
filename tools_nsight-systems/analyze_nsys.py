#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_nsys.py — 汇总分析 Nsight Systems 导出的 GPU kernel 数据，回答：
  1. 各阶段（Stage1 解码+切片 / Stage3 推理 / Stage4 后处理 / Stage5 画框+编码）GPU 耗时占比；
  2. 各 CUDA 流（Strm）的 GPU 耗时与对应阶段（流→阶段映射）；
  3. 4 条流是否真正重叠：并发度直方图、GPU 有效占用率、空闲占比；
  4. 每条流的 idle gap（相邻 kernel 之间的等待）；
  5. Top 耗时 kernel 与内存拷贝/memset 统计。

用法：
    python tools/analyze_nsys.py \
        kernels_sum.csv_cuda_gpu_kern_sum.csv \
        kernels_trace.csv_cuda_gpu_trace.csv

依赖：仅 Python 标准库（csv / collections / argparse）。
说明：这两个 CSV 只含 GPU kernel 侧信息，不含 CPU 线程；要看线程阻塞/等待，
     需另外导出 osrt_sum / cuda_api_sum（见本脚本末尾提示）。
"""

import argparse
import collections
import csv
import sys


# ---------------------------------------------------------------------------
# kernel 名 -> 细粒度类别（按本项目实际 kernel 名分类）
# ---------------------------------------------------------------------------
def classify(name: str) -> str:
    n = name.lower()

    if "[cuda memcpy" in n:
        if "device-to-host" in n:
            return "memcpy_d2h"
        if "host-to-device" in n:
            return "memcpy_h2d"
        return "memcpy"
    if "[cuda memset" in n:
        return "memset"

    # Stage 5：画框 + nvJPEG 编码（forward DCT / encoding:: / RGB->YCbCr）
    if "draw_boxes" in n:
        return "stage5_draw"
    if "nvjpeg::encoding" in n or "forwarddct" in n or "format_to_ycbcr" in n:
        return "stage5_encode"

    # Stage 1：nvJPEG 解码（inverse DCT / YCbCr->RGB）+ tile 切片
    if "dctquantinv" in n or "ycbcr_to_format" in n:
        return "stage1_decode"
    if "tile_to_nchw" in n:
        return "stage1_tile"

    # Stage 4：每 tile decode+NMS + 核心区聚合 + 全局 NMS + 排序
    if "decode_kernel" in n:
        return "stage4_decode_nms"
    if "nms_sort" in n:
        return "stage4_nms"
    if "aggregate_tile" in n:
        return "stage4_aggregate"
    if "thrust" in n or "cub" in n:
        return "stage4_sort"

    # Stage 3：TensorRT engine 内 kernel
    if ("sm80_xmma" in n or "cuint8" in n or "cutensor" in n
            or "generatednativepointwise" in n or "permutationkernel" in n
            or "_trt" in n or "tensorrt" in n or "nvinfer" in n):
        return "stage3_trt"

    return "other"


# 细粒度类别 -> 5 大阶段（用于汇总）
def stage_group(cat: str) -> str:
    if cat.startswith("stage1"):
        return "Stage1 解码+切片"
    if cat.startswith("stage3"):
        return "Stage3 推理(TRT)"
    if cat.startswith("stage4"):
        return "Stage4 后处理"
    if cat.startswith("stage5"):
        return "Stage5 画框+编码"
    if cat == "memset":
        return "内存 memset"
    if cat.startswith("memcpy"):
        return "内存 memcpy"
    return "其他/未归类"


def fmt_ns(ns: float) -> str:
    return f"{ns / 1e6:9.2f} ms"


# ---------------------------------------------------------------------------
def load_trace(path: str):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                start = int(float(r["Start (ns)"]))
                dur = int(float(r["Duration (ns)"]))
            except (KeyError, ValueError):
                continue
            rows.append({
                "start": start,
                "end": start + dur,
                "dur": dur,
                "stream": r.get("Strm", "").strip(),
                "name": r.get("Name", "").strip(),
                "cat": classify(r.get("Name", "")),
            })
    return rows


def analyze(rows):
    n = len(rows)
    wall_start = min(r["start"] for r in rows)
    wall_end = max(r["end"] for r in rows)
    wall = wall_end - wall_start
    total_gpu = sum(r["dur"] for r in rows)          # 各 kernel 时长之和（并行时重复计）
    sm_total = sum(r["dur"] for r in rows
                   if not r["cat"].startswith("memcpy") and r["cat"] != "memset")

    # ---- 按阶段 ----
    by_stage = collections.defaultdict(lambda: [0, 0])  # [time_ns, count]
    for r in rows:
        g = stage_group(r["cat"])
        by_stage[g][0] += r["dur"]
        by_stage[g][1] += 1

    # ---- 按流 ----
    by_stream = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for r in rows:
        st = r["stream"] or "?"
        by_stream[st][0] += r["dur"]
        by_stream[st][1] += 1
        by_stream[st][2][stage_group(r["cat"])] += r["dur"]

    # ---- 并发度扫描（多少条流同时在跑）----
    events = []
    for r in rows:
        events.append((r["start"], +1, r["stream"]))
        events.append((r["end"], -1, r["stream"]))
    events.sort(key=lambda x: x[0])
    active = set()
    prev_t = None
    conc_hist = collections.Counter()   # 活跃流数 -> 时间(ns)
    max_conc = 0
    for t, delta, st in events:
        if prev_t is not None and t > prev_t:
            conc_hist[min(len(active), 6)] += t - prev_t
        if delta > 0:
            active.add(st)
        else:
            active.discard(st)
        max_conc = max(max_conc, len(active))
        prev_t = t

    # ---- 每条流的 idle gap ----
    stream_gaps = {}
    stream_kernels = collections.defaultdict(list)
    for r in rows:
        stream_kernels[r["stream"]].append(r)
    for st, krs in stream_kernels.items():
        krs.sort(key=lambda x: x["start"])
        gap_total = 0
        gap_count = 0
        for a, b in zip(krs, krs[1:]):
            g = b["start"] - a["end"]
            if g > 0:
                gap_total += g
                gap_count += 1
        stream_gaps[st] = (gap_total, gap_count)

    return {
        "n": n, "wall": wall, "total_gpu": total_gpu, "sm_total": sm_total,
        "by_stage": by_stage, "by_stream": by_stream,
        "conc_hist": conc_hist, "max_conc": max_conc,
        "stream_gaps": stream_gaps,
    }


def main():
    ap = argparse.ArgumentParser(description="汇总分析 Nsight Systems GPU kernel CSV")
    ap.add_argument("sum_csv", help="kernels_sum.csv_cuda_gpu_kern_sum.csv 路径")
    ap.add_argument("trace_csv", help="kernels_trace.csv_cuda_gpu_trace.csv 路径")
    args = ap.parse_args()

    rows = load_trace(args.trace_csv)
    if not rows:
        print("trace CSV 解析为空，请检查文件路径/列名", file=sys.stderr)
        return 1
    r = analyze(rows)

    wall_ms = r["wall"] / 1e6
    busy_time = r["conc_hist"].get(0, 0)          # 0 条流 = 空闲
    busy = r["wall"] - busy_time
    gpu_occupancy = 100.0 * busy / r["wall"] if r["wall"] else 0.0
    overlap_time = sum(v for k, v in r["conc_hist"].items() if k >= 2)
    overlap_pct = 100.0 * overlap_time / busy if busy else 0.0

    print("=" * 78)
    print("Nsight Systems GPU kernel 汇总分析")
    print("=" * 78)
    print(f"kernel 总数              : {r['n']}")
    print(f"时间跨度(wall)           : {fmt_ns(r['wall'])}")
    print(f"各 kernel 时长之和        : {fmt_ns(r['total_gpu'])}  (并行流会重复计)")
    print(f"其中 SM 计算(不含拷贝)    : {fmt_ns(r['sm_total'])}")
    print(f"GPU 有效占用率(>=1 流忙)  : {gpu_occupancy:6.1f}%")
    print(f"最大并发流数              : {r['max_conc']}")
    print()

    # 并发度直方图
    print("-" * 78)
    print("并发度分布（同一时刻有多少条流在跑 kernel）")
    print("-" * 78)
    print(f"{'活跃流数':>8} {'时长':>14} {'占wall':>8}  说明")
    for k in range(0, r["max_conc"] + 1):
        v = r["conc_hist"].get(k, 0)
        pct = 100.0 * v / r["wall"] if r["wall"] else 0.0
        label = "空闲" if k == 0 else ("串行" if k == 1 else "重叠")
        print(f"{k:>8} {v/1e6:>12.2f}ms {pct:>7.1f}%  {label}")
    print(f"\n重叠时间(>=2 流同时忙): {overlap_time/1e6:.2f} ms，"
          f"占忙时 {overlap_pct:.1f}%")
    print()

    # 各阶段
    print("-" * 78)
    print("各阶段 GPU 耗时（按 kernel 名归类）")
    print("-" * 78)
    print(f"{'阶段':<22} {'kernel数':>8} {'总耗时':>14} {'占GPU总':>8}")
    for g, (t, c) in sorted(r["by_stage"].items(),
                            key=lambda x: -x[1][0]):
        pct = 100.0 * t / r["total_gpu"] if r["total_gpu"] else 0.0
        print(f"{g:<22} {c:>8} {t/1e6:>12.2f}ms {pct:>7.1f}%")
    print()

    # 各流
    print("-" * 78)
    print("各 CUDA 流（Strm）耗时与对应阶段")
    print("-" * 78)
    print(f"{'Strm':>5} {'kernel数':>8} {'总耗时':>14} {'占GPU总':>8}  主要阶段")
    for st, (t, c, stage_counter) in sorted(r["by_stream"].items(),
                                            key=lambda x: -x[1][0]):
        pct = 100.0 * t / r["total_gpu"] if r["total_gpu"] else 0.0
        dom = stage_counter.most_common(1)[0][0] if stage_counter else "?"
        gt, gc = r["stream_gaps"].get(st, (0, 0))
        print(f"{st:>5} {c:>8} {t/1e6:>12.2f}ms {pct:>7.1f}%  {dom}"
              f"   (idle gap {gt/1e6:.2f}ms/{gc}段)")
    print()

    # Top kernels（从 sum CSV）
    print("-" * 78)
    print("Top 15 耗时 kernel（来自 kernels_sum）")
    print("-" * 78)
    top = []
    try:
        with open(args.sum_csv, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    total = float(row["Total Time (ns)"])
                    inst = int(row["Instances"])
                    nm = row["Name"].strip()
                except (KeyError, ValueError):
                    continue
                top.append((total, inst, nm))
    except FileNotFoundError:
        print("  (未找到 sum CSV，跳过)")
    for total, inst, nm in sorted(top, key=lambda x: -x[0])[:15]:
        cat = classify(nm)
        print(f"  {total/1e6:9.2f}ms  x{inst:<5} {stage_group(cat):<20} {nm[:64]}")

    print()
    print("提示：如需看 CPU 线程层面的阻塞/等待，请额外导出并传给本脚本扩展：")
    print("  nsys stats --report osrt_sum     --format csv -o osrt.csv     <报告>.nsys-rep")
    print("  nsys stats --report cuda_api_sum --format csv -o cuda_api.csv <报告>.nsys-rep")
    return 0


if __name__ == "__main__":
    sys.exit(main())
