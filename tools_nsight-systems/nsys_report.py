#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nsys_report.py — Nsight Systems (.nsys-rep / .sqlite) 部署前多方位分析报告

直接解析 Nsight Systems 导出的 SQLite 数据库（比 nsys stats 的聚合 CSV 更细，
含 CPU 侧 API / 线程阻塞 / 文件 IO / NVTX / 同步事件），输出六大部分：

  1. 端到端流水线耗时拆解（Pre / H2D / TRT 推理 / D2H / Post；NVTX 优先 + 启发式）
  2. GPU 计算热点与 Kernel 微观分析（Top10 / Tensor Core 验证 / Launch 开销）
  3. 内存拷贝与数据流水线（带宽 / Pinned 检测 / 异步重叠 / Bubble）
  4. 高级特性与同步阻塞（CUDA Graph / 同步惩罚 / 多 Stream 负载）
  5. TensorRT 调度开销（CPU 下发 vs GPU 执行 / enqueue 分析）
  6. 规则化自动诊断建议

用法：
    python tools/nsys_report.py --report prof_full.nsys-rep
    python /root/my_FILE/all_gpu_NPP_lonestream_large_image_raw_engine/tools/nsys_report.py \
     --report prof_full.sqlite --out-md report.md --out-csv report.csv

技术栈：Python 标准库 sqlite3 + collections（零第三方依赖）；若装了 rich 则用
       彩色表格输出，否则回退纯文本。
"""

import argparse
import collections
import csv
import os
import re
import sqlite3
import subprocess
import sys

try:
    from rich.console import Console
    from rich.table import Table
    HAVE_RICH = True
except ImportError:
    HAVE_RICH = False

console = Console() if HAVE_RICH else None

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def ensure_sqlite(path):
    """输入 .nsys-rep 则定位/生成同名 .sqlite；输入 .sqlite 直接用。"""
    if path.endswith(".sqlite"):
        return path
    cand = path[:-len(".nsys-rep")] + ".sqlite"
    if os.path.exists(cand):
        return cand
    # 尝试用 nsys 导出（注意：-f/--force-overwrite 必须带值 true/false）
    base = path[:-len(".nsys-rep")]
    subprocess.run(
        ["nsys", "export", "-t", "sqlite", "-f", "true", path],
        check=False, capture_output=True)
    if os.path.exists(base + ".sqlite"):
        return base + ".sqlite"
    sys.exit(f"找不到 SQLite 导出，且 nsys export 失败：{path}")


def load_names(conn):
    return {r[0]: r[1] for r in conn.execute("SELECT id, value FROM StringIds")}


def load_rows(conn, table, cols):
    try:
        conn.row_factory = sqlite3.Row
        return list(conn.execute(f"SELECT {cols} FROM {table}"))
    except sqlite3.Error:
        return []


# ---------------------------------------------------------------------------
# 阶段分类
# ---------------------------------------------------------------------------
TRT_RE = re.compile(
    r"sm80_xmma|cuint8|cutensor|generatednativepointwise|permutationkernel"
    r"|_trt\b|nvinfer|tensorrt|cudnn|cublas|cudnn_infer", re.I)
TC_RE = re.compile(
    r"xmma|hmma|wmma|imma|\bmma\b|f16|fp16|i8|int8|s8|tf32|bf16|tensorcore|tensor", re.I)
NVJPEG_DECODE_RE = re.compile(r"dctquantinv|ycbcr_to_format", re.I)
NVJPEG_ENCODE_RE = re.compile(r"nvjpeg::encoding|forwarddct|format_to_ycbcr", re.I)


def classify_kernel(name):
    n = name.lower()
    if NVJPEG_DECODE_RE.search(n):
        return "pre"
    if "tile_to_nchw" in n:
        return "pre"
    if ("decode_kernel" in n or "nms_sort" in n or "aggregate_tile" in n
            or "thrust" in n or "cub::" in n):
        return "post"
    if "draw_boxes" in n or NVJPEG_ENCODE_RE.search(n):
        return "post"
    # 本项目用户侧 kernel 是封闭集合（tile/decode/nms/aggregate/draw + nvjpeg 编解码）；
    # 其余（cuSliceLayer / genericReformat / cuFillLayer / ResizeVectorized 等）均为
    # TensorRT engine 内部 kernel，直接归为 TRT 推理。
    return "trt"


STAGE_LABEL = {
    "pre": "预处理(解码+切片)",
    "h2d": "H2D 拷贝",
    "d2h": "D2H 拷贝",
    "trt": "TRT 推理",
    "post": "后处理(画框+编码)",
    "memset": "memset",
    "other": "其他/未归类",
}


def is_tensorcore(name):
    return bool(TC_RE.search(name))


# ---------------------------------------------------------------------------
# 主分析
# ---------------------------------------------------------------------------
def analyze(conn):
    names = load_names(conn)

    # ---- GPU 活动：kernel / memcpy / memset ----
    kernels = []
    for r in load_rows(conn, "CUPTI_ACTIVITY_KIND_KERNEL",
                       "start,end,streamId,demangledName,shortName,correlationId"):
        name = names.get(r["demangledName"]) or names.get(r["shortName"]) or ""
        kernels.append({
            "start": r["start"], "end": r["end"], "stream": r["streamId"],
            "name": name, "dur": r["end"] - r["start"],
            "cat": classify_kernel(name), "tc": is_tensorcore(name),
            "cid": r["correlationId"],
        })

    memcpys = []
    for r in load_rows(conn, "CUPTI_ACTIVITY_KIND_MEMCPY",
                       "start,end,streamId,bytes,copyKind,srcKind,dstKind,correlationId"):
        memcpys.append({
            "start": r["start"], "end": r["end"], "stream": r["streamId"],
            "bytes": r["bytes"] or 0, "kind": r["copyKind"],
            "src": r["srcKind"], "dst": r["dstKind"],
            "dur": r["end"] - r["start"], "cid": r["correlationId"],
        })

    memsets = []
    for r in load_rows(conn, "CUPTI_ACTIVITY_KIND_MEMSET",
                       "start,end,streamId,bytes,correlationId"):
        memsets.append({
            "start": r["start"], "end": r["end"], "stream": r["streamId"],
            "bytes": r["bytes"] or 0, "dur": r["end"] - r["start"],
            "cid": r["correlationId"],
        })

    # ---- CPU 侧：CUDA API / 同步 / NVTX / 线程 / 文件 IO ----
    apis = []
    for r in load_rows(conn, "CUPTI_ACTIVITY_KIND_RUNTIME",
                       "start,end,globalTid,nameId,correlationId"):
        apis.append({
            "start": r["start"], "end": r["end"], "tid": r["globalTid"],
            "name": names.get(r["nameId"], "?"), "dur": r["end"] - r["start"],
            "cid": r["correlationId"],
        })

    syncs = []
    for r in load_rows(conn, "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION",
                       "start,end,streamId,syncType"):
        syncs.append({"start": r["start"], "end": r["end"],
                      "stream": r["streamId"], "type": r["syncType"]})

    nvtx = []
    for r in load_rows(conn, "NVTX_EVENTS",
                       "start,end,eventType,textId,globalTid,text"):
        if r["start"] is None or r["end"] is None:
            continue  # 跳过 marker 等无起止时间的事件
        nvtx.append({
            "start": r["start"], "end": r["end"],
            "name": r["text"] or names.get(r["textId"], ""),
            "tid": r["globalTid"], "dur": r["end"] - r["start"],
        })

    osrt = []
    for r in load_rows(conn, "OSRT_API",
                       "start,end,globalTid,nameId"):
        osrt.append({
            "start": r["start"], "end": r["end"], "tid": r["globalTid"],
            "name": names.get(r["nameId"], "?"), "dur": r["end"] - r["start"],
        })

    # =====================================================================
    # 1. 流水线拆解
    # =====================================================================
    stage_time = collections.defaultdict(float)
    stage_cnt = collections.defaultdict(int)
    for k in kernels:
        stage_time[k["cat"]] += k["dur"]
        stage_cnt[k["cat"]] += 1
    for m in memcpys:
        if m["kind"] == 1:
            stage_time["h2d"] += m["dur"]; stage_cnt["h2d"] += 1
        elif m["kind"] == 2:
            stage_time["d2h"] += m["dur"]; stage_cnt["d2h"] += 1
    memset_total = sum(m["dur"] for m in memsets)
    stage_time["memset"] = memset_total
    stage_cnt["memset"] = len(memsets)

    sm_total = sum(k["dur"] for k in kernels)          # SM 计算总时长
    gpu_total = sm_total + sum(m["dur"] for m in memcpys) + memset_total

    # NVTX：TRT enqueue（优先）
    trt_enqueue_nvtx = [x for x in nvtx if "enqueue" in x["name"].lower()]
    trt_nvtx_total = sum(x["dur"] for x in trt_enqueue_nvtx)

    # =====================================================================
    # 2. Kernel 热点 / Tensor Core / Launch 开销
    # =====================================================================
    kern_by_name = collections.defaultdict(lambda: [0, 0])  # [time, count]
    for k in kernels:
        kern_by_name[k["name"]][0] += k["dur"]
        kern_by_name[k["name"]][1] += 1

    tc_time = sum(k["dur"] for k in kernels if k["tc"])
    tc_cnt = sum(1 for k in kernels if k["tc"])

    # 细碎 kernel（<5us）
    tiny_threshold = 5_000  # ns
    tiny = [k for k in kernels if k["dur"] < tiny_threshold]
    kernel_dur_sorted = sorted(k["dur"] for k in kernels)

    # =====================================================================
    # 3. 内存拷贝
    # =====================================================================
    h2d = [m for m in memcpys if m["kind"] == 1]
    d2h = [m for m in memcpys if m["kind"] == 2]
    h2d_bytes = sum(m["bytes"] for m in h2d)
    d2h_bytes = sum(m["bytes"] for m in d2h)
    h2d_time = sum(m["dur"] for m in h2d)
    d2h_time = sum(m["dur"] for m in d2h)

    pinned_used = any(m["src"] == 1 or m["dst"] == 1 for m in memcpys)
    pinned_copies = sum(1 for m in memcpys if m["src"] == 1 or m["dst"] == 1)
    host_alloc = sum(1 for a in apis
                     if "HostAlloc" in a["name"] or "MallocHost" in a["name"])

    # 并发/重叠/Bubble：对所有 GPU 活动按流做扫描
    events = []
    for k in kernels:
        events.append((k["start"], +1, k["stream"]))
        events.append((k["end"], -1, k["stream"]))
    for m in memcpys:
        events.append((m["start"], +1, m["stream"]))
        events.append((m["end"], -1, m["stream"]))
    for m in memsets:
        events.append((m["start"], +1, m["stream"]))
        events.append((m["end"], -1, m["stream"]))
    events.sort(key=lambda x: x[0])
    active = set()
    prev = None
    conc_hist = collections.Counter()
    max_conc = 0
    for t, d, st in events:
        if prev is not None and t > prev:
            conc_hist[min(len(active), 8)] += t - prev
        if d > 0:
            active.add(st)
        else:
            active.discard(st)
        max_conc = max(max_conc, len(active))
        prev = t

    wall = (max(e[0] for e in events) - min(e[0] for e in events)) if events else 0
    busy = sum(v for k, v in conc_hist.items() if k >= 1)
    idle = conc_hist.get(0, 0)
    overlap_time = sum(v for k, v in conc_hist.items() if k >= 2)

    # =====================================================================
    # 4. 同步 / CUDA Graph / 多流
    # =====================================================================
    sync_apis = [a for a in apis if re.search(
        r"Synchronize|syncMemcpy|Memcpy$|Memset$|DeviceSync", a["name"])]
    sync_apis = [a for a in sync_apis
                 if "Async" not in a["name"] or "StreamSynchronize" in a["name"]
                 or "EventSynchronize" in a["name"] or "DeviceSynchronize" in a["name"]]
    sync_total_cpu = sum(a["dur"] for a in sync_apis)

    graph_apis = [a for a in apis if re.search(r"Graph", a["name"])]

    stream_stat = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for k in kernels:
        stream_stat[k["stream"]][0] += k["dur"]
        stream_stat[k["stream"]][1] += 1
        stream_stat[k["stream"]][2][k["cat"]] += k["dur"]

    # =====================================================================
    # 5. TRT 调度开销（CPU 下发 vs GPU 执行）
    # =====================================================================
    launch_apis = [a for a in apis if re.search(
        r"LaunchKernel|LaunchKernelEx|launchKernel", a["name"])]
    launch_cpu = sum(a["dur"] for a in launch_apis)
    trt_sm = sum(k["dur"] for k in kernels if k["cat"] == "trt")
    trt_kernel_cnt = sum(1 for k in kernels if k["cat"] == "trt")

    # 仅统计本进程(image_infer)的线程：CUDA Runtime API 事件的 globalTid 即本进程线程
    app_tids = {a["tid"] for a in apis}

    # 线程阻塞：pthread_cond_wait / mutex / rwlock / sem
    wait_osrt = [o for o in osrt if o["tid"] in app_tids and re.search(
        r"cond_wait|mutex_lock|rwlock|sem_|poll|futex", o["name"])]
    wait_total = sum(o["dur"] for o in wait_osrt)

    # 文件 IO（read/fread/fwrite/fopen）
    file_io = [o for o in osrt if o["tid"] in app_tids and re.search(
        r"^read$|fread|fwrite|fopen|fclose|open64|open$|write$", o["name"])]
    file_io_total = sum(o["dur"] for o in file_io)

    # =====================================================================
    # 扩展：TRT 逐层(NVTX) / 线程角色映射 / 每线程阻塞 / 并发度
    # =====================================================================
    # 逐层聚合（排除父 range: ExecutionContext::enqueue）
    layer_agg = collections.defaultdict(lambda: [0, 0])
    for x in nvtx:
        if "enqueue" in x["name"].lower():
            continue
        layer_agg[x["name"]][0] += x["dur"]
        layer_agg[x["name"]][1] += 1

    # correlationId -> stream，用于把 CPU 线程(globalTid)映射到流/阶段
    cid2stream = {}
    for k in kernels:
        if k["cid"] is not None:
            cid2stream[k["cid"]] = k["stream"]
    for m in memcpys:
        if m["cid"] is not None:
            cid2stream[m["cid"]] = m["stream"]
    for m in memsets:
        if m["cid"] is not None:
            cid2stream[m["cid"]] = m["stream"]

    # 每流的 kernel 名集合，用于精确判定 stream -> 阶段
    stream_names = collections.defaultdict(list)
    for k in kernels:
        stream_names[k["stream"]].append(k["name"])

    def stream_role(st):
        joined = " ".join(stream_names.get(st, [])).lower()
        if "draw_boxes" in joined or "forwarddct" in joined \
                or "nvjpeg::encoding" in joined or "format_to_ycbcr" in joined:
            return "stage5 画框+编码"
        if "decode_kernel" in joined or "nms_sort" in joined \
                or "aggregate_tile" in joined:
            return "stage4 后处理"
        if "tile_to_nchw" in joined or "dctquantinv" in joined \
                or "ycbcr_to_format" in joined:
            return "stage1 解码+切片"
        if "xmma" in joined or "cuint8" in joined or "cutensor" in joined \
                or "generatednativepointwise" in joined:
            return "stage3 推理(TRT)"
        return f"stream {st}"

    # 线程(globalTid) -> 主导流 -> 角色
    tid_stream = collections.defaultdict(collections.Counter)
    for a in apis:
        if a["cid"] is not None and a["cid"] in cid2stream:
            tid_stream[a["tid"]][cid2stream[a["cid"]]] += 1
    tid_role = {}
    for tid, cnt in tid_stream.items():
        st = cnt.most_common(1)[0][0] if cnt else None
        tid_role[tid] = stream_role(st) if st is not None else "main/其他"

    # 每线程阻塞：区分 cond_wait(真等待) vs mutex/rwlock(锁开销)，只统计本进程线程
    cond_re = re.compile(r"cond_wait")
    lock_re = re.compile(r"mutex_lock|rwlock|sem_|futex")
    tid_cond = collections.defaultdict(float)
    tid_cond_cnt = collections.defaultdict(int)
    tid_lock = collections.defaultdict(float)
    tid_lock_cnt = collections.defaultdict(int)
    for o in osrt:
        if o["tid"] not in app_tids:
            continue
        if cond_re.search(o["name"]):
            tid_cond[o["tid"]] += o["dur"]
            tid_cond_cnt[o["tid"]] += 1
        elif lock_re.search(o["name"]):
            tid_lock[o["tid"]] += o["dur"]
            tid_lock_cnt[o["tid"]] += 1

    return {
        "kernels": kernels, "memcpys": memcpys, "memsets": memsets,
        "apis": apis, "syncs": syncs, "nvtx": nvtx, "osrt": osrt,
        "stage_time": stage_time, "stage_cnt": stage_cnt,
        "sm_total": sm_total, "gpu_total": gpu_total,
        "trt_enqueue_nvtx": trt_enqueue_nvtx, "trt_nvtx_total": trt_nvtx_total,
        "kern_by_name": kern_by_name,
        "tc_time": tc_time, "tc_cnt": tc_cnt,
        "tiny": tiny, "kernel_dur_sorted": kernel_dur_sorted,
        "h2d_bytes": h2d_bytes, "d2h_bytes": d2h_bytes,
        "h2d_time": h2d_time, "d2h_time": d2h_time,
        "h2d_cnt": len(h2d), "d2h_cnt": len(d2h),
        "pinned_used": pinned_used, "pinned_copies": pinned_copies,
        "host_alloc": host_alloc,
        "conc_hist": conc_hist, "max_conc": max_conc,
        "wall": wall, "busy": busy, "idle": idle, "overlap_time": overlap_time,
        "sync_apis": sync_apis, "sync_total_cpu": sync_total_cpu,
        "graph_apis": graph_apis, "stream_stat": stream_stat,
        "launch_cpu": launch_cpu, "launch_cnt": len(launch_apis),
        "trt_sm": trt_sm, "trt_kernel_cnt": trt_kernel_cnt,
        "wait_total": wait_total, "wait_osrt": wait_osrt,
        "file_io_total": file_io_total, "file_io": file_io,
        "layer_agg": layer_agg,
        "tid_role": tid_role,
        "tid_cond": tid_cond, "tid_cond_cnt": tid_cond_cnt,
        "tid_lock": tid_lock, "tid_lock_cnt": tid_lock_cnt,
    }


# ---------------------------------------------------------------------------
# 规则诊断
# ---------------------------------------------------------------------------
def diagnostics(m):
    rules = []
    # H2D/D2H 占比 & Pinned
    h2d2_pct = 100.0 * (m["h2d_time"] + m["d2h_time"]) / m["gpu_total"] if m["gpu_total"] else 0
    if h2d2_pct > 15 and not m["pinned_used"]:
        rules.append(("高", "H2D/D2H 占比 %.1f%% 且未检测到 Pinned Memory" % h2d2_pct,
                      "改用 cudaMallocHost 页锁定内存 + cudaMemcpyAsync，消除 Pageable 拷贝的同步等待"))
    elif h2d2_pct > 15:
        rules.append(("中", "H2D/D2H 占比 %.1f%% 偏高" % h2d2_pct,
                      "检查是否有不必要的显存往返；大图/码流考虑零拷贝或一次批量拷贝"))

    # 高频同步
    sync_cnt = len(m["sync_apis"])
    if sync_cnt > 0 and m["sync_total_cpu"] > 5_000_000:
        rules.append(("高", "检测到 %d 次强制同步，CPU 阻塞 %.2f ms" %
                      (sync_cnt, m["sync_total_cpu"] / NS_PER_MS),
                      "重构为全异步流水线；stage5 的 cudaStreamSynchronize 建议用事件+双缓冲替代"))
    elif sync_cnt > 0:
        rules.append(("低", "存在 %d 次同步调用（%.2f ms）" %
                      (sync_cnt, m["sync_total_cpu"] / NS_PER_MS),
                      "评估是否可合并/延后同步"))

    # 细碎 kernel / Launch 开销
    if len(m["tiny"]) > 0:
        tiny_pct = 100.0 * len(m["tiny"]) / len(m["kernels"])
        if tiny_pct > 30:
            rules.append(("高", "细碎 kernel(<5us) 占 %.1f%%（%d/%d）" %
                          (tiny_pct, len(m["tiny"]), len(m["kernels"])),
                          "CPU Launch 开销可能掩盖 GPU 计算；考虑 CUDA Graph 或 TRT 算子融合减少 launch 次数"))
    if m["launch_cnt"] > 0 and m["launch_cpu"] > 0.3 * m["sm_total"]:
        rules.append(("中", "CPU 下发 %.2f ms vs GPU 计算 %.2f ms" %
                      (m["launch_cpu"] / NS_PER_MS, m["sm_total"] / NS_PER_MS),
                      "CPU 侧下发是瓶颈，检查单线程 enqueue 是否饱和"))

    # Tensor Core
    if m["tc_time"] <= 0:
        rules.append(("高", "未检测到 Tensor Core 相关 kernel",
                      "检查 TRT 构建精度标志(FP16/INT8)、engine 是否针对 sm_86 生成、输入对齐"))

    # CUDA Graph
    if not m["graph_apis"]:
        rules.append(("提示", "未使用 CUDA Graph",
                      "若 Launch 开销大，可对固定形状的 TRT+前后处理子图尝试 cudaGraph 捕获"))

    # 重叠不足 / Bubble
    if m["wall"] > 0:
        idle_pct = 100.0 * m["idle"] / m["wall"]
        if idle_pct > 60:
            rules.append(("高", "GPU 空闲 Bubble 占 %.1f%%" % idle_pct,
                          "流水线未喂饱 GPU：检查 CPU/IO 瓶颈、ring 大小、队列背压；"
                          "注意短采样(图太少)会高估 fill/drain 占比"))
        if m["max_conc"] < 2:
            rules.append(("中", "最大并发流数 = %d（无重叠）" % m["max_conc"],
                          "检查 cudaStreamWaitEvent 依赖是否把多流串行化了"))

    # 线程等待
    if m["wait_total"] > 0:
        rules.append(("提示", "线程阻塞(cond_wait/mutex)累计 %.2f ms" %
                      (m["wait_total"] / NS_PER_MS),
                      "有界队列/ring 的背压等待；若占比高说明下游消费慢，需定位瓶颈阶段"))
    return rules


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def _pct(x, total):
    return (100.0 * x / total) if total else 0.0


def _ms(ns):
    return ns / NS_PER_MS


def render(m, title):
    lines = []
    add = lines.append
    sep = "=" * 82
    add(sep)
    add(title)
    add(sep)

    # 1 流水线
    add("\n【1】端到端流水线耗时拆解")
    add("-" * 82)
    add(f"  GPU 总活动时间(SM+拷贝+memset): {_ms(m['gpu_total']):.2f} ms"
        f"   其中 SM 计算: {_ms(m['sm_total']):.2f} ms")
    add(f"  TRT enqueue (NVTX, 含warmup)  : {_ms(m['trt_nvtx_total']):.2f} ms"
        f"  ({len(m['trt_enqueue_nvtx'])} 次)")
    add(f"  {'阶段':<26}{'事件数':>7}{'耗时(ms)':>12}{'占GPU总%':>10}")
    for cat in ["pre", "h2d", "trt", "d2h", "post", "memset", "other"]:
        t = m["stage_time"].get(cat, 0)
        c = m["stage_cnt"].get(cat, 0)
        if t <= 0 and c <= 0:
            continue
        add(f"  {STAGE_LABEL[cat]:<26}{c:>7}{_ms(t):>12.2f}{_pct(t, m['gpu_total']):>9.1f}%")

    # 2 Kernel
    add("\n【2】GPU 计算热点与 Kernel 微观分析")
    add("-" * 82)
    add(f"  Top10 热点 kernel（按总耗时）:")
    top = sorted(m["kern_by_name"].items(), key=lambda x: -x[1][0])[:10]
    for name, (t, c) in top:
        cat = classify_kernel(name)
        add(f"    {_ms(t):9.2f}ms  x{c:<5}{STAGE_LABEL[cat]:<22}{name[:58]}")
    add(f"  Tensor Core: 覆盖 {_ms(m['tc_time']):.2f}ms"
        f" ({_pct(m['tc_time'], m['sm_total']):.1f}% of SM), {m['tc_cnt']}/{len(m['kernels'])} 个 kernel")
    tc_kernels = {k["name"] for k in m["kernels"] if k["tc"]}
    add(f"    样例: {next(iter(tc_kernels), '无')[:70]}")
    add(f"  Launch 开销: 总 {len(m['kernels'])} 次 launch, 平均 {_ms(m['sm_total']/max(1,len(m['kernels']))):.3f}ms/kernel")
    if m["kernel_dur_sorted"]:
        import statistics
        add(f"    中位 {_ms(statistics.median(m['kernel_dur_sorted'])):.4f}ms, "
            f"p99 {_ms(m['kernel_dur_sorted'][int(len(m['kernel_dur_sorted'])*0.99)]):.3f}ms")
    add(f"    细碎(<5us): {len(m['tiny'])} 个 ({_pct(len(m['tiny']), len(m['kernels'])):.1f}%)")

    # 3 内存
    add("\n【3】内存拷贝与数据流水线")
    add("-" * 82)
    def bw(t, b):
        return (b / (t / NS_PER_S)) / 1e9 if t else 0  # GB/s
    add(f"  H2D: {m['h2d_cnt']} 次, {m['h2d_bytes']/1e6:8.2f} MB, "
        f"{_ms(m['h2d_time']):8.2f} ms, 有效带宽 {bw(m['h2d_time'], m['h2d_bytes']):6.2f} GB/s")
    add(f"  D2H: {m['d2h_cnt']} 次, {m['d2h_bytes']/1e6:8.2f} MB, "
        f"{_ms(m['d2h_time']):8.2f} ms, 有效带宽 {bw(m['d2h_time'], m['d2h_bytes']):6.2f} GB/s")
    add(f"  Pinned Memory: {'已使用' if m['pinned_used'] else '未使用'}"
        f"  ({m['pinned_copies']} 次 pinned 拷贝, {m['host_alloc']} 次 cudaHostAlloc/cudaMallocHost)")
    add(f"  GPU 占用: busy {_ms(m['busy']):.2f}ms ({_pct(m['busy'], m['wall']):.1f}%), "
        f"Bubble/空闲 {_ms(m['idle']):.2f}ms ({_pct(m['idle'], m['wall']):.1f}%), "
        f"最大并发 {m['max_conc']} 流")
    add(f"  重叠: {_ms(m['overlap_time']):.2f}ms ({_pct(m['overlap_time'], m['busy']):.1f}% of busy)")

    # 4 同步/高级
    add("\n【4】高级特性与同步阻塞")
    add("-" * 82)
    add(f"  CUDA Graph: {'检测到' if m['graph_apis'] else '未检测到'}"
        + (f" ({m['graph_apis'][0]['name']})" if m['graph_apis'] else ""))
    sync_names = collections.Counter(a["name"] for a in m["sync_apis"])
    add(f"  同步 API: {len(m['sync_apis'])} 次, CPU 阻塞累计 {_ms(m['sync_total_cpu']):.2f} ms")
    for nm, c in sync_names.most_common(6):
        add(f"    - {nm}: {c} 次")
    add(f"  多 Stream 负载（GPU 耗时 → 主要阶段）:")
    for st, (t, c, catc) in sorted(m["stream_stat"].items(), key=lambda x: -x[1][0]):
        dom = catc.most_common(1)[0][0] if catc else "?"
        add(f"    stream {st}: {_ms(t):8.2f}ms  x{c:<5}  {STAGE_LABEL.get(dom, dom)}")

    # 5 TRT 开销
    add("\n【5】TensorRT 调度开销")
    add("-" * 82)
    add(f"  TRT 纯 GPU 执行(SM)      : {_ms(m['trt_sm']):.2f} ms  ({m['trt_kernel_cnt']} 个 kernel)")
    add(f"  TRT enqueue(NVTX 含warmup): {_ms(m['trt_nvtx_total']):.2f} ms")
    add(f"  CPU 侧下发(launch API)   : {_ms(m['launch_cpu']):.2f} ms  ({m['launch_cnt']} 次)")
    add(f"  CPU/GPU 比(下发/执行)    : {_pct(m['launch_cpu'], m['trt_sm']):.1f}%")
    add(f"  线程阻塞(cond_wait/mutex): {_ms(m['wait_total']):.2f} ms")
    add(f"  文件 IO(read/fread/fwrite): {_ms(m['file_io_total']):.2f} ms")

    # 6 TRT 逐层
    add("\n【6】TRT 逐层耗时 Top 20 (NVTX)")
    add("-" * 82)
    add(f"  {'层名':<70}{'耗时(ms)':>10}{'次数':>7}")
    for name, (t, c) in sorted(m["layer_agg"].items(), key=lambda x: -x[1][0])[:20]:
        add(f"  {name[:70]:<70}{_ms(t):>10.2f}{c:>7}")

    # 7 线程阻塞明细（cond_wait 真等待 vs 锁开销 分开）
    add("\n【7】线程阻塞明细（cond_wait 真等待 vs 锁开销）")
    add("-" * 82)
    add(f"  {'线程角色':<18}{'cond_wait(ms)':>15}{'次数':>6}"
        f"{'锁开销(ms)':>13}{'次数':>6}   tid")
    all_tids = set(m["tid_cond"]) | set(m["tid_lock"])
    for tid in sorted(all_tids, key=lambda t: -m["tid_cond"].get(t, 0)):
        role = m["tid_role"].get(tid, "?")
        cw = m["tid_cond"].get(tid, 0)
        cwc = m["tid_cond_cnt"].get(tid, 0)
        lk = m["tid_lock"].get(tid, 0)
        lkc = m["tid_lock_cnt"].get(tid, 0)
        add(f"  {role:<18}{_ms(cw):>15.2f}{cwc:>6}{_ms(lk):>13.2f}{lkc:>6}   {tid}")
    if not all_tids:
        add("  (无线程阻塞事件)")

    # 8 并发度直方图
    add("\n【8】并发度完整直方图（同一时刻活跃的流数）")
    add("-" * 82)
    add(f"  {'活跃流数':>8}{'时长(ms)':>12}{'占wall%':>9}  说明")
    for k in range(0, m["max_conc"] + 1):
        v = m["conc_hist"].get(k, 0)
        label = "GPU 空闲" if k == 0 else ("单流串行" if k == 1 else "多流重叠")
        add(f"  {k:>8}{_ms(v):>12.2f}{_pct(v, m['wall']):>8.1f}%  {label}")

    # 9 诊断
    add("\n【9】自动化诊断建议")
    add("-" * 82)
    rules = diagnostics(m)
    if not rules:
        add("  无（各项指标正常）")
    for lvl, cond, advice in rules:
        add(f"  [{lvl}] {cond}")
        add(f"        → {advice}")
    add("\n" + sep)
    return "\n".join(lines)


def render_rich(m, title):
    # markup=False：避免报告里的 [高]/[中]/[低] 等方括号被 rich 误当样式标签
    console.print(render(m, title), markup=False)


def export_markdown(m, title, out):
    txt = render(m, title)
    # 转成简单 markdown：把分隔线替换
    md = txt.replace("=" * 82, "---").replace("-" * 82, "---")
    with open(out, "w", encoding="utf-8") as f:
        f.write("# " + title + "\n\n```text\n" + md + "\n```\n")


def export_csv(m, out):
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "metric", "value"])
        w.writerow(["pipeline", "SM计算(ms)", round(_ms(m["sm_total"]), 3)])
        w.writerow(["pipeline", "GPU总(ms)", round(_ms(m["gpu_total"]), 3)])
        for cat in ["pre", "h2d", "trt", "d2h", "post", "memset", "other"]:
            w.writerow(["pipeline", STAGE_LABEL[cat] + "(ms)",
                        round(_ms(m["stage_time"].get(cat, 0)), 3)])
        w.writerow(["memory", "H2D_MB", round(m["h2d_bytes"] / 1e6, 3)])
        w.writerow(["memory", "D2H_MB", round(m["d2h_bytes"] / 1e6, 3)])
        w.writerow(["overlap", "GPU_busy_ms", round(_ms(m["busy"]), 3)])
        w.writerow(["overlap", "GPU_idle_ms", round(_ms(m["idle"]), 3)])
        w.writerow(["sync", "sync_count", len(m["sync_apis"])])
        w.writerow(["sync", "sync_cpu_ms", round(_ms(m["sync_total_cpu"]), 3)])
        w.writerow(["trt", "trt_gpu_ms", round(_ms(m["trt_sm"]), 3)])
        w.writerow(["trt", "cpu_launch_ms", round(_ms(m["launch_cpu"]), 3)])


def main():
    ap = argparse.ArgumentParser(description="Nsight Systems 部署前分析报告")
    ap.add_argument("--report", "-r", required=True, help=".nsys-rep 或 .sqlite 文件")
    ap.add_argument("--out-md", help="导出 Markdown 报告路径")
    ap.add_argument("--out-csv", help="导出 CSV 摘要路径")
    ap.add_argument("--plain", action="store_true", help="强制纯文本输出")
    args = ap.parse_args()

    sqlite_path = ensure_sqlite(args.report)
    conn = sqlite3.connect(sqlite_path)
    m = analyze(conn)
    conn.close()

    title = f"Nsight Systems 部署前分析报告 — {os.path.basename(args.report)}"
    if HAVE_RICH and not args.plain:
        render_rich(m, title)
    else:
        print(render(m, title))

    if args.out_md:
        export_markdown(m, title, args.out_md)
        print(f"\n[已导出] Markdown: {args.out_md}")
    if args.out_csv:
        export_csv(m, args.out_csv)
        print(f"[已导出] CSV: {args.out_csv}")


if __name__ == "__main__":
    sys.exit(main())
