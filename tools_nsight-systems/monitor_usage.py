#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
monitor_usage.py — 采样一个子进程的 CPU / 内存 / GPU 使用情况。

用法：
    python tools/monitor_usage.py --interval 0.5 -- ./image_infer --config config.ini 
    python tools/monitor_usage.py --interval 0.2 --csv /tmp/usage.csv -- \
        ./image_infer --images /path/to/imgs --output /tmp/out

采样内容：
  - 系统 CPU 总占用率（/proc/stat）
  - 目标进程 CPU 占用率（/proc/<pid>/stat，可超过 100%，表示多核累加）
  - 目标进程 RSS（/proc/<pid>/status VmRSS）
  - 目标进程线程数
  - GPU 利用率、显存 used/total（nvidia-smi）
  - 容器 cgroup 内存 current/max（/sys/fs/cgroup）

不依赖第三方 Python 包。
"""

import argparse
import csv
import os
import signal
import subprocess
import sys
import time

CLK_TCK = os.sysconf("SC_CLK_TCK")


def read_system_cpu():
    """返回 (total, idle) ticks。"""
    with open("/proc/stat") as f:
        line = f.readline()
    parts = [int(x) for x in line.split()[1:]]
    # user nice system idle iowait irq softirq steal guest guest_nice
    total = sum(parts[:8])
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    return total, idle


def read_proc_cpu(pid):
    """返回目标进程累计 (utime+stime) ticks。"""
    try:
        with open(f"/proc/{pid}/stat") as f:
            data = f.read()
    except FileNotFoundError:
        return None
    # comm 可能包含空格/括号，按最后一个 ')' 切
    r = data.rfind(")")
    fields = data[r + 2:].split()
    # fields[0] = state；utime/stime 是整体第 14/15 个字段
    return int(fields[11]) + int(fields[12])


def read_proc_status(pid):
    """返回 (rss_kb, threads)。"""
    rss = 0
    threads = 0
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("Threads:"):
                    threads = int(line.split()[1])
    except FileNotFoundError:
        return None, None
    return rss, threads


def read_cgroup_mem():
    """返回 (current_bytes, max_bytes)；max 可能是 'max'。"""
    cur = None
    mx = None
    try:
        with open("/sys/fs/cgroup/memory.current") as f:
            cur = int(f.read().strip())
        with open("/sys/fs/cgroup/memory.max") as f:
            s = f.read().strip()
            mx = None if s == "max" else int(s)
    except (FileNotFoundError, ValueError):
        pass
    return cur, mx

# 这个函数是用来读取GPU使用情况，注意驱动的版本要相符。
def read_gpu():
    """返回 [(index, util%, used_mib, total_mib), ...]。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=2.0, text=True)
    except Exception:
        return []

    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1]),
                         int(parts[2]), int(parts[3])))
        except ValueError:
            continue
    return rows


def process_children(pid):
    """返回 pid 及其直接/间接子进程（用于找 GPU 上的 compute apps）。"""
    pids = {pid}
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid="],
                                      text=True, timeout=2.0)
        children = {}
        for line in out.splitlines():
            a = line.split()
            if len(a) != 2:
                continue
            p, pp = int(a[0]), int(a[1])
            children.setdefault(pp, []).append(p)
        stack = [pid]
        while stack:
            p = stack.pop()
            for c in children.get(p, []):
                if c not in pids:
                    pids.add(c)
                    stack.append(c)
    except Exception:
        pass
    return pids


def gpu_mem_for_pids(pids):
    """从 nvidia-smi compute-apps 中汇总这些 pid 的显存（MiB）。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=2.0, text=True)
    except Exception:
        return None

    total = 0
    found = False
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            p, mem = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if p in pids:
            total += mem
            found = True
    return total if found else None


def main():
    ap = argparse.ArgumentParser(
        description="采样子进程的 CPU/内存/GPU 使用情况")
    ap.add_argument("--interval", type=float, default=0.5,
                    help="采样间隔秒数（默认 0.5）")
    ap.add_argument("--csv", default=None,
                    help="把采样结果写入 CSV 文件")
    ap.add_argument("--quiet", action="store_true",
                    help="不打印每次采样，只打印汇总")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="-- 之后是要运行的程序和参数")
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("请在 -- 之后提供要运行的程序，例如: -- ./image_infer --config config.ini")

    print(f"[monitor] 启动: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd)
    pid = proc.pid

    csv_file = None
    csv_writer = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "time_s", "sys_cpu_pct", "proc_cpu_pct", "proc_rss_mib",
            "threads", "gpu_util_pct", "gpu_mem_mib", "gpu_mem_total_mib",
            "proc_gpu_mem_mib", "cgroup_mem_mib", "cgroup_max_mib",
        ])

    if not args.quiet:
        print(f"{'t(s)':>6} {'CPU%':>7} {'pCPU%':>7} {'RSS(MiB)':>9} "
              f"{'thr':>4} {'GPU%':>5} {'GPUmem(MiB)':>12} {'cgroup(MiB)':>12}")
        print("-" * 78)

    t0 = time.monotonic()
    prev_sys = read_system_cpu()
    prev_proc = read_proc_cpu(pid)

    samples = []
    peak = {
        "sys_cpu": 0.0, "proc_cpu": 0.0, "rss_mib": 0.0, "threads": 0,
        "gpu_util": 0.0, "gpu_mem": 0.0, "proc_gpu_mem": 0.0,
        "cgroup_mem": 0.0,
    }

    try:
        while True:
            time.sleep(args.interval)
            now = time.monotonic()
            elapsed = now - t0
            alive = proc.poll() is None

            sys_now = read_system_cpu()
            d_total = sys_now[0] - prev_sys[0]
            d_idle = sys_now[1] - prev_sys[1]
            sys_cpu = 100.0 * (1.0 - d_idle / d_total) if d_total > 0 else 0.0
            prev_sys = sys_now

            proc_cpu = 0.0
            rss_mib = 0.0
            threads = 0
            pnow = read_proc_cpu(pid)
            if pnow is not None and prev_proc is not None:
                d_proc = pnow - prev_proc
                proc_cpu = 100.0 * d_proc / CLK_TCK / args.interval
            prev_proc = pnow if pnow is not None else prev_proc

            rss_kb, threads = read_proc_status(pid)
            if rss_kb is not None:
                rss_mib = rss_kb / 1024.0
            else:
                threads = 0

            gpus = read_gpu()
            gpu_util = gpus[0][1] if gpus else 0
            gpu_mem = gpus[0][2] if gpus else 0
            gpu_total = gpus[0][3] if gpus else 0

            pids = process_children(pid) if alive else {pid}
            pgpu = gpu_mem_for_pids(pids)

            cg_cur, cg_max = read_cgroup_mem()
            cg_mib = cg_cur / (1024 * 1024) if cg_cur else 0.0
            cg_max_mib = cg_max / (1024 * 1024) if cg_max else None

            if not args.quiet:
                print(f"{elapsed:6.2f} {sys_cpu:7.1f} {proc_cpu:7.1f} "
                      f"{rss_mib:9.1f} {threads:4d} {gpu_util:5d} "
                      f"{gpu_mem:12d} {cg_mib:12.1f}")

            row = [f"{elapsed:.2f}", f"{sys_cpu:.1f}", f"{proc_cpu:.1f}",
                   f"{rss_mib:.1f}", threads, gpu_util, gpu_mem, gpu_total,
                   "" if pgpu is None else pgpu, f"{cg_mib:.1f}",
                   "" if cg_max_mib is None else f"{cg_max_mib:.1f}"]
            samples.append(row)
            if csv_writer:
                csv_writer.writerow(row)

            peak["sys_cpu"] = max(peak["sys_cpu"], sys_cpu)
            peak["proc_cpu"] = max(peak["proc_cpu"], proc_cpu)
            peak["rss_mib"] = max(peak["rss_mib"], rss_mib)
            peak["threads"] = max(peak["threads"], threads)
            peak["gpu_util"] = max(peak["gpu_util"], gpu_util)
            peak["gpu_mem"] = max(peak["gpu_mem"], gpu_mem)
            if pgpu is not None:
                peak["proc_gpu_mem"] = max(peak["proc_gpu_mem"], float(pgpu))
            peak["cgroup_mem"] = max(peak["cgroup_mem"], cg_mib)

            if not alive:
                break
    except KeyboardInterrupt:
        print("\n[monitor] Ctrl-C，终止子进程...")
        proc.send_signal(signal.SIGINT)

    ret = proc.wait()
    if csv_file:
        csv_file.close()

    n = max(1, len(samples))
    avg_proc_cpu = sum(float(r[2]) for r in samples) / n
    avg_gpu_util = sum(int(r[5]) for r in samples) / n

    print("\n" + "=" * 60)
    print("汇总")
    print("=" * 60)
    print(f"退出码                : {ret}")
    print(f"采样次数 / 间隔       : {len(samples)} / {args.interval:.2f}s")
    print(f"系统 CPU 峰值         : {peak['sys_cpu']:.1f}%")
    print(f"进程 CPU 峰值 / 均值  : {peak['proc_cpu']:.1f}% / {avg_proc_cpu:.1f}%")
    print(f"进程 RSS 峰值         : {peak['rss_mib']:.1f} MiB")
    print(f"线程数峰值            : {peak['threads']}")
    print(f"GPU 利用率 峰值/均值  : {peak['gpu_util']}% / {avg_gpu_util:.1f}%")
    print(f"GPU 显存 峰值         : {peak['gpu_mem']} MiB")
    if peak["proc_gpu_mem"] > 0:
        print(f"本进程 GPU 显存 峰值  : {peak['proc_gpu_mem']:.0f} MiB")
    print(f"cgroup 内存 峰值      : {peak['cgroup_mem']:.1f} MiB")
    if args.csv:
        print(f"CSV                   : {args.csv}")

    return ret


if __name__ == "__main__":
    sys.exit(main())
