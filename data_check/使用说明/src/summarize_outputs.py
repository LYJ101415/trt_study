#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
data_check 输出目录汇总分析脚本
================================

读取一次 data_check 运行目录里的 CSV / JSON，在终端打印结构化摘要，
可选另存一份 Markdown。只读文件，不修改任何数据。

用法::

    # 自动选择 outputs 下最新的一次运行
    python data_check/使用说明/summarize_outputs.py

    # 指定运行目录
    python data_check/使用说明/summarize_outputs.py data_check/outputs/deeppcb_detect_datacheck_val

    # 只看前 5 条 + 保存 Markdown
    python data_check/使用说明/summarize_outputs.py data_check/outputs/xxx --top 5 --out-md summary.md

依赖：仅 Python 标准库，无需安装 pandas。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_CHECK_DIR = SCRIPT_DIR.parent
OUTPUTS_DIR = DATA_CHECK_DIR / "outputs"


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def configure_stdio() -> None:
    """Windows 终端中文/emoji 兼容。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_file(run_dir: Path, pattern: str) -> Optional[Path]:
    files = sorted(run_dir.glob(pattern))
    return files[-1] if files else None


def as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(str(value))
        return v if v == v else default  # 过滤 NaN
    except (TypeError, ValueError):
        return default


def parse_json_field(value: Any) -> Dict[str, Any]:
    """CSV 中形如 '{"open": 3}' 的字段。"""
    if not value:
        return {}
    try:
        obj = json.loads(str(value))
        return obj if isinstance(obj, dict) else {}
    except (TypeError, ValueError):
        return {}


def display_width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        for ch in str(text)
    )


def pad(text: Any, width: int) -> str:
    s = str(text)
    return s + " " * max(0, width - display_width(s))


def format_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    """按中文显示宽度对齐的简单表格。"""
    columns = len(headers)
    widths = [display_width(h) for h in headers]
    for row in rows:
        for i in range(columns):
            widths[i] = max(widths[i], display_width(row[i] if i < len(row) else ""))
    lines = [
        "  ".join(pad(h, widths[i]) for i, h in enumerate(headers)),
        "  ".join("-" * widths[i] for i in range(columns)),
    ]
    for row in rows:
        lines.append(
            "  ".join(
                pad(row[i] if i < len(row) else "", widths[i])
                for i in range(columns)
            )
        )
    return lines


def basename(path: str) -> str:
    return Path(str(path)).name


def fmt(value: Any, nd: int = 2) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    return str(value)


class Reporter:
    """收集各段内容，统一打印 / 保存。"""

    def __init__(self) -> None:
        self.blocks: List[tuple] = []

    def add(self, title: str, lines: Iterable[Any]) -> None:
        self.blocks.append((title, [str(line) for line in lines]))

    def print_all(self) -> None:
        for title, lines in self.blocks:
            print()
            print("=" * 76)
            print(title)
            print("=" * 76)
            for line in lines:
                print(line)

    def write_markdown(self, path: Path, run_dir: Path) -> None:
        out: List[str] = [
            "# data_check 输出摘要",
            "",
            f"- 运行目录：`{run_dir}`",
            f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
        ]
        for title, lines in self.blocks:
            out.append(f"## {title}")
            out.append("")
            out.append("```text")
            out.extend(lines)
            out.append("```")
            out.append("")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(out), encoding="utf-8")
        print(f"\nMarkdown 已保存: {path}")


# ---------------------------------------------------------------------------
# 选择运行目录
# ---------------------------------------------------------------------------

def resolve_run_dir(arg: Optional[str]) -> Path:
    if arg:
        path = Path(arg).expanduser().resolve()
        if path.is_file():
            path = path.parent
        if not path.is_dir():
            raise SystemExit(f"运行目录不存在: {path}")
        return path

    if not OUTPUTS_DIR.is_dir():
        raise SystemExit(
            f"没有找到 outputs 目录: {OUTPUTS_DIR}\n"
            "请先运行一次 data_check，或手动传入运行目录。"
        )
    candidates = [
        d for d in OUTPUTS_DIR.iterdir()
        if d.is_dir() and any(d.glob("*.csv"))
    ]
    if not candidates:
        raise SystemExit(f"{OUTPUTS_DIR} 下没有包含 CSV 的运行目录。")

    def newest(d: Path) -> float:
        times = [f.stat().st_mtime for f in d.iterdir() if f.is_file()]
        return max(times) if times else 0.0

    return max(candidates, key=newest)


# ---------------------------------------------------------------------------
# 各段汇总
# ---------------------------------------------------------------------------

def _overview_data(run_dir: Path) -> Dict[str, Any]:
    """优先 dataset_summary，并用 audit_summary 的统计补全缺失字段。

    dataset_summary 不含面积/宽高比统计，而 audit_summary 有；
    两个文件合并后总览信息最完整。
    """
    merged: Dict[str, Any] = {}
    path = find_file(run_dir, "dataset_summary_*.json")
    if path:
        merged.update(read_json(path))
    path = find_file(run_dir, "audit_summary_*.json")
    if path:
        data = read_json(path)
        stats = data.get("statistics", {}) or {}
        # 先放 audit 统计，再让 dataset_summary 的已有字段覆盖
        merged = {**stats, **merged}
        merged.setdefault("task", data.get("task"))
        merged.setdefault("split", data.get("split"))
    return merged


def add_overview(run_dir: Path, rep: Reporter) -> Dict[str, Any]:
    data = _overview_data(run_dir)
    if not data:
        rep.add("1. 数据总览", ["未找到 dataset_summary / audit_summary，跳过。"])
        return {}

    lines = [
        f"任务: {data.get('task', '-')}     split: {data.get('split', '-')}     "
        f"数据集: {data.get('dataset', '-')}",
        "",
    ]
    table = [
        ["图片数", fmt(data.get("num_images"))],
        ["标注实例数", fmt(data.get("num_objects"))],
        ["负样本数", fmt(data.get("num_negative_images"))],
        ["类别数", fmt(data.get("num_classes"))],
        ["类别不平衡比", fmt(data.get("class_imbalance_ratio"))],
        ["每图实例数均值", fmt(data.get("objects_per_image_mean"))],
        ["每图实例数最大值", fmt(data.get("objects_per_image_max"))],
        [
            "图片尺寸范围",
            f"{fmt(data.get('image_width_min'))}~{fmt(data.get('image_width_max'))}"
            f" x {fmt(data.get('image_height_min'))}~{fmt(data.get('image_height_max'))}",
        ],
        ["归一化面积均值", fmt(data.get("bbox_area_norm_mean"), 6)],
        ["宽高比均值 / 中位数",
         f"{fmt(data.get('aspect_mean'))} / {fmt(data.get('aspect_median'))}"],
    ]
    if "num_corrupt_images" in data:
        table.append(["损坏图片数", fmt(data.get("num_corrupt_images"))])
    lines.extend(format_table(["项目", "数值"], table))

    # 自动提示
    hints: List[str] = []
    ratio = as_float(data.get("class_imbalance_ratio"), 1.0)
    if ratio >= 3:
        hints.append(f"类别不平衡比 {ratio:.2f} >= 3，建议补数据/过采样/类别权重。")
    elif ratio >= 1.5:
        hints.append(f"类别不平衡比 {ratio:.2f}，轻度不平衡，可先观察弱类指标。")
    if as_int(data.get("num_corrupt_images")) > 0:
        hints.append("存在损坏图片，必须修复或删除。")
    if as_int(data.get("num_images")) and as_int(data.get("num_negative_images")) == 0:
        hints.append("没有负样本：如果实际场景有纯背景图，建议补一些，降低背景误检。")
    if as_int(data.get("objects_per_image_max")) >= 30:
        hints.append("单图目标数 >= 30，检查 max_det / NMS / 是否需要切片推理。")
    if hints:
        lines.append("")
        lines.append("提示：")
        lines.extend(f"- {h}" for h in hints)

    rep.add("1. 数据总览", lines)
    return data


def add_class_distribution(run_dir: Path, rep: Reporter, top: int,
                           overview: Dict[str, Any]) -> None:
    path = find_file(run_dir, "class_distribution_*.csv")
    if not path:
        rep.add("2. 类别分布", ["未找到 class_distribution_*.csv，跳过。"])
        return

    rows = read_csv(path)
    if not rows:
        rep.add("2. 类别分布", ["class_distribution CSV 为空。"])
        return

    rows.sort(key=lambda r: -as_int(r.get("object_count")))
    table_rows = []
    for r in rows:
        table_rows.append([
            r.get("class_name", "-"),
            as_int(r.get("object_count")),
            as_int(r.get("image_count")),
            f"{as_float(r.get('image_ratio')) * 100:.1f}%",
            f"{as_float(r.get('avg_per_image')):.2f}",
            f"{as_float(r.get('area_median_px')):.0f}",
            f"{as_float(r.get('aspect_median')):.2f}",
        ])
    lines = format_table(
        ["类别", "实例数", "图片数", "图片占比", "每图实例", "面积中位数px", "宽高比中位数"],
        table_rows,
    )

    counts = [as_int(r.get("object_count")) for r in rows]
    mean_count = sum(counts) / len(counts) if counts else 0.0
    hints: List[str] = []
    for r in rows:
        name = r.get("class_name", "-")
        img_ratio = as_float(r.get("image_ratio"))
        area_med = as_float(r.get("area_median_px"))
        asp = as_float(r.get("aspect_median"))
        count = as_int(r.get("object_count"))
        if img_ratio < 0.2:
            hints.append(
                f"{name}: 只出现在 {img_ratio * 100:.1f}% 的图片中，样本覆盖偏低。"
            )
        if 0 < area_med < 1024:
            hints.append(
                f"{name}: 面积中位数 {area_med:.0f} px²（约 <32×32），属于小目标，"
                "训练分辨率/切片要重点关注。"
            )
        if 0 < asp < 0.5 or asp > 2.0:
            hints.append(f"{name}: 宽高比中位数 {asp:.2f}，长条目标较多，注意 anchor/增强。")
        if mean_count and count < mean_count * 0.5:
            hints.append(f"{name}: 实例数只有平均值的 {count / mean_count:.0%}，偏少。")
    if not hints:
        hints.append("各类数量与尺寸差异不大，未发现明显异常。")

    lines.append("")
    lines.append("提示：")
    lines.extend(f"- {h}" for h in hints)
    rep.add("2. 类别分布", lines)


def add_image_stats(run_dir: Path, rep: Reporter, top: int) -> None:
    path = find_file(run_dir, "image_stats_*.csv")
    if not path:
        rep.add("3. 图片级统计", ["未找到 image_stats_*.csv，跳过。"])
        return

    rows = read_csv(path)
    if not rows:
        rep.add("3. 图片级统计", ["image_stats CSV 为空。"])
        return

    total = len(rows)
    negatives = [r for r in rows if as_int(r.get("is_negative")) == 1]
    label_errors = [r for r in rows if (r.get("label_error") or "").strip()]
    missing_labels = [r for r in rows if as_int(r.get("label_file_exists")) == 0]
    single_class = [r for r in rows if as_int(r.get("num_classes")) == 1]
    objects = [as_int(r.get("num_objects")) for r in rows]

    lines = [
        f"图片数: {total}",
        f"负样本: {len(negatives)} ({len(negatives) / total:.1%})",
        f"标签解析错误: {len(label_errors)}",
        f"缺少标签文件: {len(missing_labels)}",
        f"单类别图片: {len(single_class)} ({len(single_class) / total:.1%})",
        f"每图实例数: 均值 {sum(objects) / total:.2f}, 最大 {max(objects)}, 最小 {min(objects)}",
    ]

    crowded = sorted(rows, key=lambda r: -as_int(r.get("num_objects")))[:top]
    lines.append("")
    lines.append(f"最拥挤图片 Top {min(top, len(crowded))}：")
    table_rows = []
    for r in crowded:
        class_counts = parse_json_field(r.get("class_counts"))
        class_text = ", ".join(f"{k}:{v}" for k, v in class_counts.items())
        table_rows.append([
            basename(r.get("filepath", "")),
            as_int(r.get("num_objects")),
            as_int(r.get("num_classes")),
            class_text[:60],
        ])
    lines.extend(format_table(["图片", "目标数", "类别数", "类别组成"], table_rows))

    if negatives:
        lines.append("")
        lines.append("负样本示例：")
        for r in negatives[:top]:
            lines.append(f"- {basename(r.get('filepath', ''))}")

    if label_errors:
        lines.append("")
        lines.append("标签错误示例（详见 label_issues CSV）：")
        for r in label_errors[:top]:
            lines.append(f"- {basename(r.get('filepath', ''))}: {r.get('label_error')}")

    rep.add("3. 图片级统计", lines)


def add_image_class_stats(run_dir: Path, rep: Reporter, top: int) -> None:
    """汇总 image_class_stats 长表：每类最大/最小目标与极端宽高比。"""
    path = find_file(run_dir, "image_class_stats_*.csv")
    if not path:
        rep.add("3b. 逐图逐类统计（min/max）", [
            "未找到 image_class_stats_*.csv（旧版本输出或未重跑），跳过。",
        ])
        return

    rows = read_csv(path)
    if not rows:
        rep.add("3b. 逐图逐类统计（min/max）", ["image_class_stats CSV 为空。"])
        return

    lines = [f"数据行数: {len(rows)}（一行 = 一张图里的一个类别）"]

    # 每类：全数据集范围内最小/最大的单个目标
    by_class: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_class.setdefault(r.get("class_name", "unknown"), []).append(r)

    biggest_rows = []
    smallest_rows = []
    for name, items in by_class.items():
        mx = max(items, key=lambda r: as_float(r.get("area_max_px")))
        mn = min(items, key=lambda r: as_float(r.get("area_min_px")))
        biggest_rows.append([
            name,
            fmt(as_float(mx.get("area_max_px"))),
            basename(mx.get("filepath", "")),
        ])
        smallest_rows.append([
            name,
            fmt(as_float(mn.get("area_min_px"))),
            basename(mn.get("filepath", "")),
        ])

    biggest_rows.sort(key=lambda r: -as_float(r[1]))
    smallest_rows.sort(key=lambda r: as_float(r[1]))

    lines.append("")
    lines.append("每类最大目标（按面积降序）：")
    lines.extend(format_table(["类别", "最大面积px", "所在图片"], biggest_rows[:top]))
    lines.append("")
    lines.append("每类最小目标（按面积升序）：")
    lines.extend(format_table(["类别", "最小面积px", "所在图片"], smallest_rows[:top]))

    extreme = [
        r for r in rows
        if as_float(r.get("aspect_max")) > 5 or (
            as_float(r.get("aspect_min")) > 0
            and as_float(r.get("aspect_min")) < 0.2
        )
    ]
    lines.append("")
    if extreme:
        extreme.sort(key=lambda r: -as_float(r.get("aspect_max")))
        lines.append(f"极端宽高比（aspect_max>5 或 aspect_min<0.2）: {len(extreme)} 行，示例：")
        table_rows = []
        for r in extreme[:top]:
            table_rows.append([
                basename(r.get("filepath", "")),
                r.get("class_name", ""),
                fmt(as_float(r.get("aspect_min")), 3),
                fmt(as_float(r.get("aspect_max")), 3),
                fmt(as_float(r.get("area_max_px"))),
            ])
        lines.extend(format_table(
            ["图片", "类别", "aspect_min", "aspect_max", "最大面积px"],
            table_rows,
        ))
    else:
        lines.append("未发现极端宽高比（aspect_max>5 或 aspect_min<0.2）。")

    rep.add("3b. 逐图逐类统计（min/max）", lines)


def add_audit(run_dir: Path, rep: Reporter, top: int) -> None:
    summary_path = find_file(run_dir, "audit_summary_*.json")
    issue_path = find_file(run_dir, "audit_issues_*.csv")
    if not summary_path and not issue_path:
        rep.add("4. 数据审计", ["未找到 audit_summary / audit_issues，可能关闭了审计。"])
        return

    lines: List[str] = []
    if summary_path:
        data = read_json(summary_path)
        stats = data.get("statistics", {}) or {}
        levels = data.get("issue_counts_by_level", {}) or {}
        codes = data.get("issue_counts_by_code", {}) or {}
        duplicates = data.get("duplicates", {}) or {}

        lines.append(
            f"审计 split: {', '.join(data.get('splits_audited', [])) or '-'}    "
            f"图片: {stats.get('num_images', '-')}    实例: {stats.get('num_objects', '-')}"
        )
        lines.append(
            "问题数: " + ", ".join(f"{k}={v}" for k, v in sorted(levels.items()))
            if levels else "问题数: 0（没有 INFO/WARN/ERROR）"
        )
        if codes:
            lines.append("")
            lines.append("问题代码 Top：")
            for code, count in sorted(codes.items(), key=lambda kv: -kv[1])[:top]:
                lines.append(f"- {code}: {count}")

        if duplicates:
            lines.append("")
            lines.append("重复检查：")
            lines.append(
                f"- 完全重复组: {duplicates.get('exact_groups', 0)}"
                f"（跨 split {duplicates.get('exact_cross_split_groups', 0)}）"
            )
            lines.append(
                f"- 近重复候选: {duplicates.get('near_pair_count', 0)} 对；"
                f"确认重复: {duplicates.get('near_duplicate_count', 0)} 对；"
                f"标签冲突: {duplicates.get('near_label_conflict_count', 0)} 对"
            )
            if duplicates.get("near_cross_split_pairs", 0):
                lines.append(
                    f"- 跨 split 近重复: {duplicates.get('near_cross_split_pairs')} 对，"
                    "存在数据泄漏风险。"
                )

    if issue_path:
        issues = read_csv(issue_path)
        lines.append("")
        lines.append(f"问题明细共 {len(issues)} 条。")
        if issues:
            grouped = Counter(
                (r.get("level", "?"), r.get("code", "?")) for r in issues
            )
            lines.append("按级别+代码统计：")
            for (level, code), count in grouped.most_common(top):
                lines.append(f"- [{level}] {code}: {count}")
            errors = [r for r in issues if r.get("level") == "ERROR"]
            if errors:
                lines.append("")
                lines.append("ERROR 示例：")
                for r in errors[:top]:
                    lines.append(
                        f"- {r.get('file', '-')}:{r.get('line', '0')} "
                        f"{r.get('code')} — {r.get('message')}"
                    )

    rep.add("4. 数据审计", lines)


def add_duplicates(run_dir: Path, rep: Reporter, top: int) -> None:
    exact_path = find_file(run_dir, "duplicates_exact_*.csv")
    near_path = find_file(run_dir, "duplicates_near_*.csv")
    leak_path = find_file(run_dir, "cross_split_leakage_*.csv")
    if not exact_path and not near_path and not leak_path:
        rep.add("5. 重复与泄漏", ["未找到重复/泄漏文件，可能关闭了审计。"])
        return

    lines: List[str] = []
    if exact_path:
        rows = read_csv(exact_path)
        cross = [r for r in rows if as_int(r.get("cross_split")) == 1]
        lines.append(
            f"完全重复组: {len(rows)}，涉及 {sum(as_int(r.get('count')) for r in rows)} 个文件，"
            f"跨 split 组: {len(cross)}"
        )
        if rows:
            for r in rows[:top]:
                lines.append(
                    f"- md5={r.get('md5', '-')[:12]}… count={r.get('count')} "
                    f"cross_split={r.get('cross_split')}"
                )
    else:
        lines.append("完全重复: 未生成（可能未开启审计）。")

    if near_path:
        rows = read_csv(near_path)
        similar = [r for r in rows if as_int(r.get("image_similar")) == 1]
        dup = [r for r in similar if as_int(r.get("is_duplicate")) == 1]
        conflict = [r for r in similar if as_int(r.get("label_conflict")) == 1]
        lines.append("")
        lines.append(
            f"近重复候选: {len(rows)} 对；视觉相似: {len(similar)} 对；"
            f"确认重复: {len(dup)} 对；标签冲突: {len(conflict)} 对"
        )
        if conflict:
            lines.append("")
            lines.append("标签冲突对（必须人工复核）：")
            for r in conflict[:top]:
                lines.append(
                    f"- {basename(r.get('a_path', ''))} ↔ {basename(r.get('b_path', ''))} "
                    f"(hamming={r.get('hamming')}, MAD={r.get('pixel_mad')}, "
                    f"diff_ratio={r.get('diff_ratio')})"
                )
        elif dup:
            lines.append("")
            lines.append("确认重复对（建议去重）：")
            for r in dup[:top]:
                lines.append(
                    f"- {basename(r.get('a_path', ''))} ↔ {basename(r.get('b_path', ''))}"
                )
    else:
        lines.append("近重复: 未生成（可能使用了 --no-near-dup）。")

    if leak_path:
        rows = read_csv(leak_path)
        lines.append("")
        lines.append(f"跨 split 泄漏条目: {len(rows)}")
        for r in rows[:top]:
            lines.append(
                f"- [{r.get('type')}] {r.get('splits')}: {r.get('files')}"
            )

    rep.add("5. 重复与泄漏", lines)


def add_clusters(run_dir: Path, rep: Reporter, top: int) -> None:
    path = find_file(run_dir, "clusters_*.csv")
    if not path:
        rep.add("6. 聚类", ["未找到 clusters_*.csv，可能没有聚类或样本太少。"])
        return

    rows = read_csv(path)
    if not rows:
        rep.add("6. 聚类", ["clusters CSV 为空。"])
        return

    for r in rows:
        r["_n"] = as_int(r.get("num_samples"))

    rows.sort(key=lambda r: -r["_n"])
    sizes = [r["_n"] for r in rows]
    singletons = [r for r in rows if r["_n"] == 1]
    tiny = [r for r in rows if r["_n"] <= 3]

    lines = [
        f"簇数量: {len(rows)}",
        f"样本数范围: {min(sizes)} ~ {max(sizes)}",
        f"单样本簇: {len(singletons)} 个",
        f"<=3 样本的小簇: {len(tiny)} 个",
        "",
        f"最大的 {min(top, len(rows))} 个簇：",
    ]
    table_rows = []
    for r in rows[:top]:
        table_rows.append([
            f"cluster_{r.get('cluster_id')}",
            r["_n"],
            r.get("dominant_class", "-"),
            r.get("class_counts", "")[:50],
        ])
    lines.extend(format_table(["簇", "样本数", "主导类别", "类别组成"], table_rows))

    if tiny:
        lines.append("")
        lines.append("建议优先抽查的小簇：")
        for r in tiny[:top]:
            # example_files 是 JSON list，不是 dict
            try:
                example_list = json.loads(r.get("example_files") or "[]")
            except (TypeError, ValueError):
                example_list = []
            first = basename(example_list[0]) if example_list else "-"
            lines.append(
                f"- cluster_{r.get('cluster_id')} ({r['_n']} 张, "
                f"主导类 {r.get('dominant_class', '-')}) 示例: {first}"
            )

    rep.add("6. 聚类", lines)


def add_embeddings(run_dir: Path, rep: Reporter, top: int) -> None:
    path = find_file(run_dir, "embedding_points_*.csv")
    if not path:
        rep.add("7. 图像嵌入", ["未找到 embedding_points_*.csv，跳过。"])
        return

    rows = read_csv(path)
    if not rows:
        rep.add("7. 图像嵌入", ["embedding_points CSV 为空。"])
        return

    xs = [as_float(r.get("x")) for r in rows]
    ys = [as_float(r.get("y")) for r in rows]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    classes = Counter(r.get("dominant_class", "unknown") for r in rows)

    def dist(r: Dict[str, str]) -> float:
        dx = as_float(r.get("x")) - cx
        dy = as_float(r.get("y")) - cy
        return (dx * dx + dy * dy) ** 0.5

    outliers = sorted(rows, key=dist, reverse=True)[:top]

    lines = [
        f"图片数: {len(rows)}",
        f"x 范围: {min(xs):.4f} ~ {max(xs):.4f}",
        f"y 范围: {min(ys):.4f} ~ {max(ys):.4f}",
        f"主导类别分布: " + ", ".join(
            f"{k}={v}" for k, v in classes.most_common()
        ),
        "",
        f"离群图片 Top {min(top, len(outliers))}（离中心最远）：",
    ]
    table_rows = []
    for r in outliers:
        table_rows.append([
            basename(r.get("filepath", "")),
            r.get("dominant_class", "-"),
            as_int(r.get("num_objects")),
            f"{dist(r):.4f}",
        ])
    lines.extend(format_table(["图片", "主导类别", "目标数", "离中心距离"], table_rows))
    lines.append("")
    lines.append("说明：坐标只表示相对位置，没有物理单位；离群图建议在 FiftyOne 里逐张查看。")

    rep.add("7. 图像嵌入", lines)


def add_eval(run_dir: Path, rep: Reporter, top: int) -> None:
    class_path = find_file(run_dir, "per_class_*.csv")
    image_path = find_file(run_dir, "per_image_*.csv")
    detection_path = find_file(run_dir, "per_detection_*.csv")
    summary_path = find_file(run_dir, "error_summary_*.json")

    if not any([class_path, image_path, detection_path, summary_path]):
        rep.add(
            "8. 模型评估",
            ["未找到评估文件（per_class / per_image / per_detection / error_summary）。",
             "说明这次没有提供 --model / --predictions-json / --eval-only。"],
        )
        return

    lines: List[str] = []

    if summary_path:
        data = read_json(summary_path)
        lines.append(
            f"图片: {data.get('num_images', '-')}  GT: {data.get('gt_count', '-')}  "
            f"预测: {data.get('pred_count', '-')}"
        )
        lines.append(
            f"TP={data.get('tp')}  FP={data.get('fp')}  FN={data.get('fn')}  "
            f"P={as_float(data.get('precision')):.4f}  "
            f"R={as_float(data.get('recall')):.4f}  "
            f"F1={as_float(data.get('f1')):.4f}"
        )
        fp_types = data.get("fp_types") or {}
        fn_types = data.get("fn_types") or {}
        if fp_types:
            lines.append("FP 类型: " + ", ".join(f"{k}={v}" for k, v in fp_types.items()))
        if fn_types:
            lines.append("FN 类型: " + ", ".join(f"{k}={v}" for k, v in fn_types.items()))
        lines.append("")

    if class_path:
        rows = read_csv(class_path)
        rows.sort(key=lambda r: as_float(r.get("f1")))
        lines.append(f"逐类指标（按 F1 升序，最差在前）：")
        table_rows = []
        for r in rows[:max(top, len(rows))]:
            table_rows.append([
                r.get("class_name", "-"),
                as_int(r.get("gt_count")),
                as_int(r.get("pred_count")),
                as_int(r.get("tp")),
                as_int(r.get("fp")),
                as_int(r.get("fn")),
                f"{as_float(r.get('precision')):.3f}",
                f"{as_float(r.get('recall')):.3f}",
                f"{as_float(r.get('f1')):.3f}",
            ])
        lines.extend(format_table(
            ["类别", "GT", "Pred", "TP", "FP", "FN", "P", "R", "F1"],
            table_rows,
        ))

        hints: List[str] = []
        for r in rows:
            name = r.get("class_name", "-")
            f1 = as_float(r.get("f1"))
            recall = as_float(r.get("recall"))
            fp_total = sum(as_int(r.get(k)) for k in (
                "fp_background", "fp_class_confusion", "fp_duplicate", "fp_localization"
            ))
            fn_total = sum(as_int(r.get(k)) for k in (
                "fn_small_object", "fn_missed"
            ))
            if f1 < 0.5 and as_int(r.get("gt_count")) > 0:
                hints.append(f"{name}: F1={f1:.3f} 偏低，优先处理。")
            if recall < 0.5 and as_int(r.get("gt_count")) > 0:
                hints.append(f"{name}: Recall={recall:.3f} 偏低，漏检较多。")
            if as_int(r.get("fn_small_object")) > max(1, fn_total // 2):
                hints.append(f"{name}: 漏检以 small_object 为主，考虑提高分辨率/切片。")
            if as_int(r.get("fp_background")) > max(1, fp_total // 2):
                hints.append(f"{name}: 误检以 background 为主，考虑补负样本/提高阈值。")
            if as_int(r.get("fp_class_confusion")) > max(1, fp_total // 2):
                hints.append(f"{name}: 误检以 class_confusion 为主，检查相似类定义。")
            if as_int(r.get("fp_duplicate")) > 0:
                hints.append(f"{name}: 存在重复框，检查 NMS IoU 阈值。")
        if hints:
            lines.append("")
            lines.append("提示：")
            lines.extend(f"- {h}" for h in hints[:top * 2])
        lines.append("")

    if image_path:
        rows = read_csv(image_path)
        rows.sort(
            key=lambda r: -(as_int(r.get("fp")) + as_int(r.get("fn")))
        )
        lines.append(f"问题最多的图片 Top {min(top, len(rows))}：")
        table_rows = []
        for r in rows[:top]:
            table_rows.append([
                basename(r.get("filepath", "")),
                as_int(r.get("gt_count")),
                as_int(r.get("pred_count")),
                as_int(r.get("tp")),
                as_int(r.get("fp")),
                as_int(r.get("fn")),
            ])
        lines.extend(format_table(
            ["图片", "GT", "Pred", "TP", "FP", "FN"], table_rows
        ))
        lines.append("")

    if detection_path:
        rows = read_csv(detection_path)
        fp_types = Counter()
        fn_types = Counter()
        for r in rows:
            status = r.get("status")
            error = r.get("error_type") or "-"
            if status == "fp":
                fp_types[error] += 1
            elif status == "fn":
                fn_types[error] += 1
        if fp_types:
            lines.append("逐对象 FP 类型: " +
                         ", ".join(f"{k}={v}" for k, v in fp_types.most_common()))
        if fn_types:
            lines.append("逐对象 FN 类型: " +
                         ", ".join(f"{k}={v}" for k, v in fn_types.most_common()))
        # 低置信度 FP
        low_fp = [
            r for r in rows
            if r.get("status") == "fp"
            and r.get("confidence") not in ("", None)
            and as_float(r.get("confidence")) < 0.3
        ]
        if low_fp:
            lines.append(
                f"置信度 <0.3 的 FP: {len(low_fp)} 个，"
                "可尝试提高 conf 阈值快速降误检。"
            )

    rep.add("8. 模型评估", lines or ["评估文件为空。"])


def add_mistakenness(run_dir: Path, rep: Reporter, top: int) -> None:
    path = find_file(run_dir, "mistakenness_*.csv")
    if not path:
        return
    rows = read_csv(path)
    if not rows:
        return
    rows.sort(key=lambda r: -as_float(r.get("mistakenness")))
    lines = [f"可疑度最高的 {min(top, len(rows))} 张图："]
    table_rows = []
    for r in rows[:top]:
        table_rows.append([
            basename(r.get("filepath", "")),
            f"{as_float(r.get('mistakenness')):.4f}",
            r.get("possible_missing", "-"),
            r.get("possible_spurious", "-"),
        ])
    lines.extend(format_table(
        ["图片", "mistakenness", "possible_missing", "possible_spurious"],
        table_rows,
    ))
    lines.append("")
    lines.append("值越高越可疑；possible_missing/spurious >0 表示可能存在漏标/错标。")
    rep.add("9. mistakenness 可疑样本", lines)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(
        description="汇总 data_check 输出目录里的 CSV/JSON，打印分析摘要。"
    )
    parser.add_argument(
        "run_dir", nargs="?", default=None,
        help="运行目录；默认取 data_check/outputs 下最新目录",
    )
    parser.add_argument(
        "--top", type=int, default=10,
        help="排行榜显示条数（默认 10）",
    )
    parser.add_argument(
        "--out-md", default=None,
        help="可选：把摘要另存为 Markdown 文件",
    )
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run_dir)
    print(f"分析目录: {run_dir}")

    rep = Reporter()
    overview = add_overview(run_dir, rep)
    add_class_distribution(run_dir, rep, args.top, overview)
    add_image_stats(run_dir, rep, args.top)
    add_image_class_stats(run_dir, rep, args.top)
    add_audit(run_dir, rep, args.top)
    add_duplicates(run_dir, rep, args.top)
    add_clusters(run_dir, rep, args.top)
    add_embeddings(run_dir, rep, args.top)
    add_eval(run_dir, rep, args.top)
    add_mistakenness(run_dir, rep, args.top)

    rep.print_all()

    if args.out_md:
        out_path = Path(args.out_md)
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        rep.write_markdown(out_path, run_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
