#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
FiftyOne 派生字段 / 视图筛选工具（适配 data_check 的 detect / segment / pose）
================================================================================

背景
----
在 FiftyOne App 的 Filters 侧栏里，默认只能按样本自带的字段筛选
（split、image_width、image_height、num_objects ...），
不能直接按「实例像素面积」「实例宽高比」筛选。

本脚本读取 data_check 已经建好的 FiftyOne 数据集，追加派生字段并保存
常用筛选视图，**不改标注、不改原始数据文件、不重建数据集**。

适配三种标签类型
----------------
    detect  : ground_truth           是 fo.Detections
    segment : ground_truth           是 fo.Polylines（真实掩膜面积）
    pose    : ground_truth           是 fo.Keypoints
    segment/pose 还有 ground_truth_boxes（fo.Detections，外接框）

脚本会自动识别标签字段类型，并把派生字段写到对应位置：

    Detectons  -> ground_truth.detections.area_px ...
    Polylines  -> ground_truth.polylines.area_px ...
    Keypoints  -> ground_truth.keypoints.area_px ...

样本级字段（App Filters 侧栏可直接拖数值范围）
----------------------------------------------
    image_aspect        图片宽/高
    min_box_area_px     该图最小实例面积（像素²；segment 为掩膜面积）
    max_box_area_px     该图最大实例面积
    mean_box_area_px    该图实例平均面积
    min_bbox_area_px    该图最小外接框面积
    max_bbox_area_px    该图最大外接框面积
    mean_bbox_area_px   该图平均外接框面积
    min_box_aspect      该图最小实例宽高比 w/h
    max_box_aspect      该图最大实例宽高比 w/h
    max_box_elongation  该图最大「细长程度」= max(aspect, 1/aspect)
                        （>1 偏宽，<1 偏高；3 表示横向或纵向 3:1）
    min_box_w_px / max_box_w_px   实例宽度的最小/最大值（像素）
    min_box_h_px / max_box_h_px   实例高度的最小/最大值（像素）

实例级字段（在标签对象内部，可逐框筛选）
----------------------------------------
    area_px       实例面积（detect/pose 为框面积；segment 为多边形面积）
    bbox_area_px  外接框面积
    aspect        外接框宽高比 w/h
    w_px / h_px   外接框宽/高（像素）

保存视图（App 顶部视图选择器 / Saved views）
--------------------------------------------
    qc_<split>_area_lt_<N>        含面积 < N 的实例的图片
    qc_<split>_area_gt_<N>        含面积 > N 的实例的图片（指定 --max-area-px 时）
    qc_<split>_aspect_gt_<A>      含细长实例（elongation > A）的图片
    qc_<split>_area_or_aspect     以上条件的并集

用法
----
    conda activate fiftyone_env

    # 自动选择 data_check 数据集，计算字段 + 建视图 + 启动 App
    python data_check\使用说明\src\fiftyone_derived_filter.py

    # 指定数据集名（不是输出目录路径）
    python /root/my_FILE/fiftyone_file/data_check/使用说明/src/fiftyone_derived_filter.py --dataset deeppcb_segment_datacheck

    # 只计算不启动 App，并打印分位数帮助选阈值
    python data_check\使用说明\src\fiftyone_derived_filter.py --no-launch

    # 自定义阈值，只处理 val
    python data_check\使用说明\src\fiftyone_derived_filter.py --area-px 600 --aspect 3 --splits val

    # 终端直接列出命中图片
    python data_check\使用说明\src\fiftyone_derived_filter.py --no-launch --list-matches

    # 删除本脚本新增的字段和 qc_ 前缀视图
    python data_check\使用说明\src\fiftyone_derived_filter.py --drop

说明
----
* 数据集参数既可以写数据集名，也可以写 data_check 的输出目录；
  写目录时会自动从目录名 / dataset_summary_*.json 推断数据集名。
* 同一时间尽量只开一个 FiftyOne 会话。App 还开着又跑本脚本时，新会话启动
  mongod 可能撞上数据库锁（DBPathInUse），脚本会自动等几秒重试；仍然失败
  就关掉旧终端 / App，或在任务管理器里结束 mongod.exe 后重试。
* 如果重新运行 main.py 且使用 --overwrite，数据集会重建，派生字段会消失，
  再跑一次本脚本即可。
* App 已打开时，新增字段后刷新页面即可看到。
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Windows 控制台编码兜底（放在 import fiftyone 之前，
# 否则 “没有 fiftyone” 的提示本身会变成乱码）
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import fiftyone as fo
    import fiftyone.core.labels as fol
    from fiftyone import ViewField as F
except ImportError:
    print(f"[FATAL] 当前 Python 没有 fiftyone：{sys.executable}")
    print("请用装有 FiftyOne 的解释器运行，例如：")
    print(r"  D:\anaconda_1\envs\fiftyone_env\python.exe "
          r"data_check\使用说明\src\fiftyone_derived_filter.py --no-launch")
    raise SystemExit(2)


# ============================================================================
# 复用 data_check 的面积/框计算，保证和 image_stats / class_distribution 一致
# ============================================================================

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[3]   # .../fiftyone_file
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from data_check.raw_data_analysis import (  # type: ignore
        get_label_objects,
        object_area_px,
        object_bbox,
    )
    _USING_PROJECT_HELPERS = True
except Exception:  # 独立运行时兜底
    _USING_PROJECT_HELPERS = False

    def get_label_objects(label_obj):
        if label_obj is None:
            return []
        if isinstance(label_obj, fol.Detections):
            return list(label_obj.detections)
        if isinstance(label_obj, fol.Polylines):
            return list(label_obj.polylines)
        if isinstance(label_obj, fol.Keypoints):
            return list(label_obj.keypoints)
        return []

    def object_bbox(obj):
        if isinstance(obj, fol.Detection):
            bb = getattr(obj, "bounding_box", None)
            return [float(v) for v in bb] if bb is not None and len(bb) == 4 else None
        xs, ys = [], []
        if isinstance(obj, fol.Polyline):
            for shape in (obj.points or []):
                for p in shape:
                    if len(p) >= 2:
                        xs.append(float(p[0]))
                        ys.append(float(p[1]))
        elif isinstance(obj, fol.Keypoint):
            for p in (obj.points or []):
                if len(p) >= 2:
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))
        if not xs:
            return None
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2 - x1, y2 - y1]

    def object_area_px(obj, img_w, img_h):
        if img_w <= 0 or img_h <= 0:
            return 0.0
        if isinstance(obj, fol.Polyline):
            total = 0.0
            for shape in (obj.points or []):
                pts = [(float(p[0]) * img_w, float(p[1]) * img_h)
                       for p in shape if len(p) >= 2]
                if len(pts) < 3:
                    continue
                s = 0.0
                for i in range(len(pts)):
                    x1, y1 = pts[i]
                    x2, y2 = pts[(i + 1) % len(pts)]
                    s += x1 * y2 - x2 * y1
                total += abs(s) * 0.5
            if total > 0:
                return float(total)
        bb = object_bbox(obj)
        if bb is None:
            return 0.0
        return float(bb[2] * img_w * bb[3] * img_h)


# ============================================================================
# 配置
# ============================================================================

DEFAULT_SPLITS: Sequence[str] = ()      # 空 = 自动读取数据集里的所有 split
DEFAULT_AREA_PX = 600.0                 # 小目标阈值
DEFAULT_ASPECT = 3.0                    # 细长程度阈值
VIEW_PREFIX = "qc_"

# 样本级字段（名称 -> 解释）
SAMPLE_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("image_aspect", "图片宽/高"),
    ("min_box_area_px", "最小实例面积 px²（segment 为掩膜面积）"),
    ("max_box_area_px", "最大实例面积 px²"),
    ("mean_box_area_px", "平均实例面积 px²"),
    ("min_bbox_area_px", "最小外接框面积 px²"),
    ("max_bbox_area_px", "最大外接框面积 px²"),
    ("mean_bbox_area_px", "平均外接框面积 px²"),
    ("min_box_aspect", "最小实例宽高比 w/h"),
    ("max_box_aspect", "最大实例宽高比 w/h"),
    ("max_box_elongation", "最大细长程度 max(aspect, 1/aspect)"),
    ("min_box_w_px", "最小实例宽度 px"),
    ("max_box_w_px", "最大实例宽度 px"),
    ("min_box_h_px", "最小实例高度 px"),
    ("max_box_h_px", "最大实例高度 px"),
)

# 实例级字段（挂在标签对象上）
OBJECT_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("area_px", "实例面积 px²"),
    ("bbox_area_px", "外接框面积 px²"),
    ("aspect", "外接框宽高比 w/h"),
    ("w_px", "外接框宽度 px"),
    ("h_px", "外接框高度 px"),
)

LABEL_TYPES = (fol.Detections, fol.Polylines, fol.Keypoints)


# ============================================================================
# 数据集 / 标签字段识别
# ============================================================================

def repair_stale_count(ds) -> None:
    """修复 MongoDB 非正常退出后“有数据但计数为 0”的问题。

    现象：FiftyOne App 打开是空白，``len(dataset)`` 为 0，
    但 ``dataset.first()`` 能取到样本、图片文件也都存在。
    原因是集合的快速计数元数据（``collStats.count``）没有恢复。
    执行一次 ``validate`` 即可修正。
    """
    try:
        col = ds._sample_collection
        if col.estimated_document_count() > 0:
            return
        if ds.first() is None:
            return
        col.database.command("validate", col.name, full=True)
        print(f"[修复] 样本计数元数据异常，已修正为 {col.estimated_document_count()} 张")
    except Exception as e:
        print(f"[WARN] 样本计数修复失败（不影响字段计算）：{e}")


def _retry_db_call(fn, what: str, attempts: int = 4, delay_s: float = 3.0):
    """执行一次需要连 MongoDB 的调用，遇到并发会话竞态时重试。

    背景：同时开两个 FiftyOne 会话（最常见：App 还开着，又跑本脚本）时，
    后启动的会话会尝试再起一个 mongod，撞上 ``DBPathInUse`` 后子进程立刻退出。
    FiftyOne 1.22 的 ``fiftyone/core/service.py`` 在等端口时没有捕获取
    子进程列表抛出的 ``psutil.NoSuchProcess``，于是整个 ``get_db_conn()``
    直接崩掉，报错停在 ``conn = foo.get_db_conn()``。

    对方会话把 mongod 起好之后，再调用就能正常连上已有实例，
    所以这里做几次短重试，而不是把 traceback 丢给用户。
    """
    last: Optional[BaseException] = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - 需要按消息判断第三方异常
            last = e
            text = f"{type(e).__name__}: {e}"
            retryable = any(
                k in text
                for k in ("NoSuchProcess", "DBPathInUse", "ServerSelectionTimeout")
            )
            if not retryable or i == attempts:
                break
            print(
                f"[等待] 另一个 FiftyOne 会话正在占用数据库"
                f"（{what}：{type(e).__name__}），{delay_s:.0f}s 后重试 {i}/{attempts} ..."
            )
            time.sleep(delay_s)

    print(f"[FATAL] 连不上 FiftyOne 数据库（{what}）：{type(last).__name__}: {last}")
    print("常见原因：")
    print("  1) 另一个终端 / FiftyOne App 还开着（先关掉那个终端再重试）；")
    print("  2) 有残留的 mongod.exe 占着数据库目录：")
    print("     任务管理器 → 详细信息 → 结束 mongod.exe，然后重新运行本脚本。")
    raise SystemExit(2)


def load_dataset_retry(name: str):
    """加载数据集（带并发会话重试）。"""
    return _retry_db_call(lambda: fo.load_dataset(name), "加载数据集")


def resolve_dataset_name(arg: Optional[str]) -> str:
    """把「数据集名」或「data_check 输出目录」统一解析成已有数据集名。"""
    names = _retry_db_call(fo.list_datasets, "列出数据集")
    if not names:
        print("[FATAL] 当前 FiftyOne 里没有任何数据集。")
        print("请先运行 main.py 构建数据集，例如：")
        print("  D:\\anaconda_1\\envs\\fiftyone_env\\python.exe data_check\\main.py "
              "--dataset-yaml <你的yaml> --task detect --split val --no-launch")
        raise SystemExit(2)

    if arg is None:
        # 只自动选择 data_check 建的数据集，避免误选其它项目的数据集
        candidates = [n for n in names if "datacheck" in n]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            candidates = names
        print("[FATAL] 无法自动确定要用哪个数据集，请用 --dataset 指定。")
        print(f"现有数据集: {names}")
        raise SystemExit(2)

    if arg in names:
        return arg

    # 尝试当作目录：从 dataset_summary_*.json 或目录名推断
    path = Path(arg)
    if path.exists() and path.is_dir():
        for summary in path.glob("dataset_summary_*.json"):
            try:
                with open(summary, encoding="utf-8") as f:
                    name = json.load(f).get("dataset")
                if name in names:
                    return name
            except Exception:
                pass
        base = path.name
        for candidate in (base, base.rsplit("_", 1)[0], base.rsplit("_", 2)[0]):
            if candidate in names:
                return candidate

    print(f"[FATAL] 找不到 FiftyOne 数据集 {arg!r}")
    print(f"现有数据集: {names}")
    print("提示：--dataset 应该写数据集名（如 deeppcb_segment_datacheck），")
    print("      也可以直接写 outputs 下的运行目录，脚本会自动推断。")
    raise SystemExit(2)


def _doc_type_of(field) -> Optional[type]:
    return getattr(field, "document_type", None)


def _subfield_for_doc_type(doc_type: Optional[type]) -> Optional[str]:
    if doc_type is None:
        return None
    if issubclass(doc_type, fol.Detections):
        return "detections"
    if issubclass(doc_type, fol.Polylines):
        return "polylines"
    if issubclass(doc_type, fol.Keypoints):
        return "keypoints"
    return None


def resolve_label_field(ds) -> Tuple[str, str]:
    """返回 (标签字段名, 子字段名)，如 ("ground_truth", "polylines")。"""
    schema = ds.get_field_schema()
    sample = ds.first()

    for name in ("ground_truth", "ground_truth_boxes", "predictions"):
        field = schema.get(name)
        if field is None:
            continue

        sub = _subfield_for_doc_type(_doc_type_of(field))
        if sub is not None:
            return name, sub

        # schema 推断失败时看第一条样本的实际值
        if sample is not None:
            val = sample[name]
            if isinstance(val, fol.Detections):
                return name, "detections"
            if isinstance(val, fol.Polylines):
                return name, "polylines"
            if isinstance(val, fol.Keypoints):
                return name, "keypoints"

    raise RuntimeError(
        "数据集中找不到可识别的标签字段（Detections / Polylines / Keypoints）。"
        f"现有字段: {list(schema.keys())}"
    )


def _split_of(sample) -> str:
    try:
        return str(sample["split"] or "-")
    except Exception:
        return "-"


def _image_size(sample) -> Tuple[float, float]:
    w = h = 0.0
    try:
        w = float(sample["image_width"] or 0.0)
        h = float(sample["image_height"] or 0.0)
    except Exception:
        pass
    if w <= 0 or h <= 0:
        meta = sample.get_field("metadata") if hasattr(sample, "get_field") else None
        if meta is not None:
            w = w or float(getattr(meta, "width", 0) or 0)
            h = h or float(getattr(meta, "height", 0) or 0)
    return w, h


# ============================================================================
# 字段
# ============================================================================

def ensure_fields(ds, object_prefix: str) -> List[str]:
    """只追加不存在的字段；返回本次新增的字段名。"""
    existing = set(ds.get_field_schema(flat=True))
    added: List[str] = []

    for name, desc in SAMPLE_FIELDS:
        if name in existing:
            continue
        ds.add_sample_field(name, fo.FloatField, description=desc)
        added.append(name)

    for name, desc in OBJECT_FIELDS:
        path = f"{object_prefix}.{name}"
        if path in existing:
            continue
        ds.add_sample_field(path, fo.FloatField, description=desc)
        added.append(path)

    return added


# ============================================================================
# 计算派生字段
# ============================================================================

def compute_derived_fields(
    ds, label_field: str, object_prefix: str
) -> Dict[str, Dict[str, Any]]:
    """遍历所有样本，写入样本级和实例级派生字段。"""
    stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "images": 0,
        "with_objects": 0,
        "object_areas": [],
        "object_aspects": [],
        "image_min_area": [],
        "image_max_elongation": [],
    })

    total_samples = 0
    total_objects = 0

    for sample in ds.iter_samples(progress=True, autosave=True):
        split = _split_of(sample)
        st = stats[split]
        st["images"] += 1
        total_samples += 1

        w_img, h_img = _image_size(sample)
        sample["image_aspect"] = (w_img / h_img) if h_img > 0 else None

        label_obj = sample[label_field]
        objects = get_label_objects(label_obj)

        areas: List[float] = []
        bbox_areas: List[float] = []
        aspects: List[float] = []
        widths: List[float] = []
        heights: List[float] = []
        elongations: List[float] = []

        for obj in objects:
            area_px = float(object_area_px(obj, int(w_img), int(h_img)))
            bb = object_bbox(obj)
            if bb is None:
                bbox_area = 0.0
                w_px = h_px = 0.0
                aspect = None
            else:
                w_px = float(bb[2]) * w_img
                h_px = float(bb[3]) * h_img
                bbox_area = w_px * h_px
                aspect = (w_px / h_px) if h_px > 0 and w_px > 0 else None

            obj["area_px"] = area_px
            obj["bbox_area_px"] = bbox_area
            obj["aspect"] = aspect
            obj["w_px"] = w_px
            obj["h_px"] = h_px

            areas.append(area_px)
            bbox_areas.append(bbox_area)
            widths.append(w_px)
            heights.append(h_px)
            if aspect is not None:
                aspects.append(aspect)
                elongations.append(max(aspect, 1.0 / aspect))
            total_objects += 1

        if objects:
            # 把修改后的标签容器写回样本，确保实例级字段落库
            sample[label_field] = label_obj
            st["with_objects"] += 1

        sample["min_box_area_px"] = min(areas) if areas else None
        sample["max_box_area_px"] = max(areas) if areas else None
        sample["mean_box_area_px"] = (sum(areas) / len(areas)) if areas else None
        sample["min_bbox_area_px"] = min(bbox_areas) if bbox_areas else None
        sample["max_bbox_area_px"] = max(bbox_areas) if bbox_areas else None
        sample["mean_bbox_area_px"] = (
            sum(bbox_areas) / len(bbox_areas) if bbox_areas else None
        )
        sample["min_box_aspect"] = min(aspects) if aspects else None
        sample["max_box_aspect"] = max(aspects) if aspects else None
        sample["max_box_elongation"] = max(elongations) if elongations else None
        sample["min_box_w_px"] = min(widths) if widths else None
        sample["max_box_w_px"] = max(widths) if widths else None
        sample["min_box_h_px"] = min(heights) if heights else None
        sample["max_box_h_px"] = max(heights) if heights else None

        if areas:
            st["object_areas"].extend(areas)
            st["object_aspects"].extend(aspects)
            st["image_min_area"].append(min(areas))
            # 退化目标（只有一个点/宽高为 0）没有 aspect，也就没有 elongation
            if elongations:
                st["image_max_elongation"].append(max(elongations))

    print(f"[计算] 样本 {total_samples} 个，实例 {total_objects} 个")
    return stats


# ============================================================================
# 阈值参考
# ============================================================================

def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values or np is None:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def print_threshold_guide(stats: Dict[str, Dict[str, Any]],
                          splits: Sequence[str]) -> None:
    """打印分位数，帮助用户挑 area / aspect 阈值。"""
    print("\n--- 阈值参考（分位数，帮助你选 --area-px / --max-area-px / --aspect）---")
    print(f"{'split':<10}{'图片':>6}{'有实例':>7}"
          f"{'实例面积p5':>12}{'p50':>10}{'p95':>10}"
          f"{'图最小面积p5':>14}{'图细长p95':>12}{'最大':>9}")
    for split in splits:
        st = stats.get(split)
        if not st:
            print(f"{split:<10}(不存在)")
            continue
        areas = st["object_areas"]
        img_min = st["image_min_area"]
        elon = st["image_max_elongation"]
        vals = [
            _percentile(areas, 5),
            _percentile(areas, 50),
            _percentile(areas, 95),
            _percentile(img_min, 5),
            _percentile(elon, 95),
            (max(elon) if elon else None),
        ]
        fmt = ["-" if v is None else f"{v:.1f}" for v in vals]
        print(f"{split:<10}{st['images']:>6}{st['with_objects']:>7}"
              f"{fmt[0]:>12}{fmt[1]:>10}{fmt[2]:>10}"
              f"{fmt[3]:>14}{fmt[4]:>12}{fmt[5]:>9}")


# ============================================================================
# 视图
# ============================================================================

def _tag(value: float) -> str:
    """把 600.0 / 2.5 转成视图名里安全的形式：600 / 2p5。"""
    return f"{value:g}".replace(".", "p").replace("-", "m")


def _split_base(ds, split: str):
    if split == "all" or "split" not in ds.get_field_schema():
        return ds
    return ds.match(F("split") == split)


def _count(view) -> int:
    """稳定地数视图里的样本数。

    不用 ``len(view)`` / ``view.count()``：MongoDB 非正常退出后，
    集合的 estimated count 可能暂时为 0（明明有数据却显示 0 张）。
    用 ``count("id")`` 走真实聚合，结果可靠。
    """
    try:
        return int(view.count("id"))
    except Exception:
        return len(view)


def build_views(ds, splits: Sequence[str], area_px: float,
                max_area_px: Optional[float], aspect: float):
    """返回 {视图类型: {split: (view, count)}}。"""
    area_expr = F("min_box_area_px") < area_px
    large_expr = F("max_box_area_px") > max_area_px if max_area_px else None
    elong_expr = F("max_box_elongation") > aspect

    result: Dict[str, Dict[str, Tuple[Any, int]]] = {
        "small": {}, "large": {}, "aspect": {}, "combined": {},
    }

    for split in splits:
        base = _split_base(ds, split)
        if _count(base) == 0:
            print(f"[WARN] split={split!r} 没有样本，跳过")
            continue

        pieces = [area_expr, elong_expr]
        if large_expr is not None:
            pieces.append(large_expr)
        union = pieces[0]
        for expr in pieces[1:]:
            union = union | expr

        small = base.match(area_expr)
        elongated = base.match(elong_expr)
        combined = base.match(union)

        result["small"][split] = (small, _count(small))
        result["aspect"][split] = (elongated, _count(elongated))
        result["combined"][split] = (combined, _count(combined))
        if large_expr is not None:
            large = base.match(large_expr)
            result["large"][split] = (large, _count(large))

    return result


def save_views(ds, splits: Sequence[str], area_px: float,
               max_area_px: Optional[float], aspect: float) -> None:
    views = build_views(ds, splits, area_px, max_area_px, aspect)

    atag = _tag(area_px)
    xtag = _tag(aspect)
    gtag = _tag(max_area_px) if max_area_px else None

    for split in splits:
        if split not in views["small"]:
            continue

        ds.save_view(
            f"{VIEW_PREFIX}{split}_area_lt_{atag}",
            views["small"][split][0],
            description=f"{split}: 含面积 < {area_px:g} px² 的实例的图片",
            overwrite=True,
        )
        ds.save_view(
            f"{VIEW_PREFIX}{split}_aspect_gt_{xtag}",
            views["aspect"][split][0],
            description=(f"{split}: 含细长实例（细长程度 > {aspect:g}，"
                         f"即宽高比 > {aspect:g} 或 < {1.0 / aspect:g}）的图片"),
            overwrite=True,
        )
        ds.save_view(
            f"{VIEW_PREFIX}{split}_area_or_aspect",
            views["combined"][split][0],
            description=(f"{split}: 含小实例（< {area_px:g}px²）"
                         + (f"、大实例（> {max_area_px:g}px²）" if max_area_px else "")
                         + f" 或细长实例（> {aspect:g}:1）的图片"),
            overwrite=True,
        )
        if gtag:
            ds.save_view(
                f"{VIEW_PREFIX}{split}_area_gt_{gtag}",
                views["large"][split][0],
                description=f"{split}: 含面积 > {max_area_px:g} px² 的实例的图片",
                overwrite=True,
            )

    print("\n--- 保存视图与命中数量 ---")
    for split in splits:
        if split not in views["small"]:
            continue
        total = _count(_split_base(ds, split))
        print(f"[{split}] 共 {total} 张")
        print(f"  {VIEW_PREFIX}{split}_area_lt_{atag}: "
              f"{views['small'][split][1]} 张（有实例 < {area_px:g} px²）")
        if gtag:
            print(f"  {VIEW_PREFIX}{split}_area_gt_{gtag}: "
                  f"{views['large'][split][1]} 张（有实例 > {max_area_px:g} px²）")
        print(f"  {VIEW_PREFIX}{split}_aspect_gt_{xtag}: "
              f"{views['aspect'][split][1]} 张（有实例细长程度 > {aspect:g}）")
        print(f"  {VIEW_PREFIX}{split}_area_or_aspect: "
              f"{views['combined'][split][1]} 张（并集）")


# ============================================================================
# 终端列命中图片
# ============================================================================

def list_matches(ds, splits: Sequence[str], area_px: float,
                 max_area_px: Optional[float], aspect: float, limit: int) -> None:
    expr = F("min_box_area_px") < area_px
    expr = expr | (F("max_box_elongation") > aspect)
    if max_area_px:
        expr = expr | (F("max_box_area_px") > max_area_px)

    base = _split_base(ds, "all")
    if "split" in ds.get_field_schema() and "all" not in splits:
        base = ds.match(F("split").is_in(list(splits)))
    view = base.match(expr)
    n_matches = _count(view)

    print(f"\n--- 命中图片（前 {limit} 条，共 {n_matches} 条）---")
    for i, sample in enumerate(view):
        if i >= limit:
            print(f"  ...（剩余 {n_matches - limit} 条省略）")
            break
        print(f"  {_split_of(sample)}/{Path(sample.filepath).name}"
              f"  min_area={sample['min_box_area_px']}"
              f"  max_area={sample['max_box_area_px']}"
              f"  elongation={sample['max_box_elongation']}")


# ============================================================================
# 删除本脚本新增的字段 / 视图
# ============================================================================

def drop_derived(ds, object_prefix: str) -> None:
    existing = set(ds.get_field_schema(flat=True))
    removed: List[str] = []

    # 先删实例级，再删样本级
    for name, _ in OBJECT_FIELDS[::-1]:
        path = f"{object_prefix}.{name}"
        if path in existing:
            ds.delete_sample_field(path, error_level=2)
            removed.append(path)
    for name, _ in SAMPLE_FIELDS[::-1]:
        if name in existing:
            ds.delete_sample_field(name, error_level=2)
            removed.append(name)

    views = [v for v in ds.list_saved_views() if v.startswith(VIEW_PREFIX)]
    for name in views:
        ds.delete_saved_view(name)

    print(f"[清理] 删除字段 {len(removed)} 个：{removed}")
    print(f"[清理] 删除视图 {len(views)} 个：{views}")


# ============================================================================
# 启动 App
# ============================================================================

def launch_app(ds, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            print(f"\n[ERROR] 端口 {port} 已被占用（可能已有 App 在运行）。")
            print(f"  方案 1：关掉旧 App 后重跑，或用 --port {port + 1}")
            print("  方案 2：直接刷新已打开的 App 页面，数据集已写入新字段和视图")
            return

    print(f"\n[App] 启动 FiftyOne App: http://localhost:{port}")
    print("[App] 打开后：顶部视图选择器选 qc_* 视图；")
    print("[App] 或在 Filters 侧栏用 min_box_area_px / max_box_elongation 拖范围。")
    session = fo.launch_app(ds, port=port, auto=True)
    try:
        session.wait()
    except KeyboardInterrupt:
        print("\n[App] 已退出")


# ============================================================================
# CLI
# ============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="给 data_check 的 FiftyOne 数据集追加实例面积/宽高比派生字段和筛选视图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""
示例:
  python data_check\使用说明\src\fiftyone_derived_filter.py --no-launch
  python data_check\使用说明\src\fiftyone_derived_filter.py --dataset deeppcb_segment_datacheck
  python data_check\使用说明\src\fiftyone_derived_filter.py --area-px 600 --aspect 3 --splits val
  python data_check\使用说明\src\fiftyone_derived_filter.py --no-launch --list-matches
  python data_check\使用说明\src\fiftyone_derived_filter.py --drop
        """,
    )
    p.add_argument("--dataset", default=None,
                   help="FiftyOne 数据集名，或 outputs 下的运行目录；不传则自动选择")
    p.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS),
                   help="要建立保存视图的 split；不传则自动读取数据集所有 split")
    p.add_argument("--area-px", type=float, default=DEFAULT_AREA_PX,
                   help=f"小实例面积阈值，默认 {DEFAULT_AREA_PX:g} px²")
    p.add_argument("--max-area-px", type=float, default=None,
                   help="大实例面积阈值（可选）；指定后会额外生成 area_gt 视图")
    p.add_argument("--aspect", type=float, default=DEFAULT_ASPECT,
                   help=f"细长程度阈值，默认 {DEFAULT_ASPECT:g}（3 = 3:1）")
    p.add_argument("--label-field", default=None,
                   help="标签字段名；不传则自动识别 ground_truth / ground_truth_boxes")
    p.add_argument("--no-launch", action="store_true",
                   help="只写字段/视图并打印统计，不启动 App")
    p.add_argument("--port", type=int, default=5151,
                   help="FiftyOne App 端口，默认 5151")
    p.add_argument("--list-matches", action="store_true",
                   help="在终端列出命中阈值的图片")
    p.add_argument("--limit", type=int, default=50,
                   help="--list-matches 最多打印多少条，默认 50")
    p.add_argument("--drop", action="store_true",
                   help="删除本脚本新增的字段和 qc_ 前缀视图")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.aspect <= 0:
        print("[FATAL] --aspect 必须大于 0")
        return 2
    if args.max_area_px is not None and args.max_area_px <= args.area_px:
        print("[FATAL] --max-area-px 必须大于 --area-px")
        return 2

    dataset_name = resolve_dataset_name(args.dataset)
    ds = load_dataset_retry(dataset_name)
    repair_stale_count(ds)
    print(f"[数据集] {dataset_name}: {_count(ds)} 个样本")

    label_field, subfield = resolve_label_field(ds)
    if args.label_field:
        if args.label_field not in ds.get_field_schema():
            print(f"[FATAL] 字段 {args.label_field!r} 不在数据集里")
            return 2
        label_field = args.label_field
        field = ds.get_field_schema().get(label_field)
        subfield = _subfield_for_doc_type(_doc_type_of(field)) or subfield

    object_prefix = f"{label_field}.{subfield}"
    print(f"[标签] {label_field}（{subfield}），实例级字段写到 {object_prefix}.*")
    print(f"[阈值] 小实例 < {args.area_px:g} px²"
          + (f"，大实例 > {args.max_area_px:g} px²" if args.max_area_px else "")
          + f"；细长程度 > {args.aspect:g}")

    if args.drop:
        drop_derived(ds, object_prefix)
        return 0

    # 自动读取 split
    if args.splits:
        splits = list(args.splits)
    elif "split" in ds.get_field_schema():
        splits = sorted({s for s in ds.distinct("split") if s})
    else:
        splits = ["all"]
    print(f"[split] {splits}")

    added = ensure_fields(ds, object_prefix)
    if added:
        print(f"[字段] 新增 {len(added)} 个：{added}")
    else:
        print("[字段] 派生字段已存在，本次只刷新数值")

    stats = compute_derived_fields(ds, label_field, object_prefix)
    print_threshold_guide(stats, splits)

    save_views(ds, splits, args.area_px, args.max_area_px, args.aspect)

    if args.list_matches:
        list_matches(ds, splits, args.area_px, args.max_area_px,
                     args.aspect, args.limit)

    if not args.no_launch:
        launch_app(ds, args.port)
    else:
        print("\n[提示] 已跳过启动 App。查看已保存视图：")
        print(f"  python -c \"import fiftyone as fo; "
              f"fo.launch_app(fo.load_dataset('{dataset_name}'), port={args.port})\"")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
