#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/data_loader.py
=========================

把 YOLOv8 的三种数据集格式读入 FiftyOne：

- ``detect`` : ``class cx cy w h``
- ``segment``: ``class x1 y1 x2 y2 ...``（归一化多边形）
- ``pose``  : ``class cx cy w h x1 y1 v1 x2 y2 v2 ...``

FiftyOne 标签类型与坐标约定
---------------------------
- ``fo.Detection.bounding_box``：``[x, y, w, h]``，**归一化到 [0,1]**
- ``fo.Polyline.points``：``[[[x1,y1], [x2,y2], ...]]``，**归一化**
  - 外层 list 表示“一个对象可以有多个形状”
  - ``closed=True, filled=True`` 表示多边形/实例 mask，
    FiftyOne 评估时会用多边形几何 IoU（需要 ``shapely``）
- ``fo.Keypoint.points``：``[[x1,y1], [x2,y2], ...]``，**归一化**
  - ``confidence`` 是**每个关键点一个值**的 list
  - YOLO 的 ``v=0``（未标注）用 ``[nan, nan]`` 表示，
    FiftyOne 的 OKS 计算会跳过 NaN 关键点

数据加载的鲁棒性
----------------
1. YAML 里的 ``path`` 可能是错的（例如 DeepPCB 的 YAML 写的是
   ``D:/CV_yolov8/...``），会自动回退到 YAML 所在目录。
2. ``val`` 既可以是图片目录，也可以是列出图片路径的 ``.txt``。
3. 标签文件按多组候选路径查找，兼容
   ``images/val`` -> ``labels/val``、同目录 ``.txt`` 等结构。
4. 缺失标签文件按“负样本”处理（可配置为报错）。
5. 坏行、类别越界、坐标非法都会记录到 ``label_issues.csv``，不会中断。
6. 损坏图片默认跳过并记录；可配置为保留。
7. 数据集默认 ``persistent=True``，进程退出后仍然存在。
8. 只允许操作本工具创建的数据集；避免误删原有 ``deeppcb_yolo``。
"""

from __future__ import annotations

import csv
import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

import fiftyone as fo
import fiftyone.core.labels as fol
from fiftyone import ViewField as F

try:  # 兼容 python -m data_check.main 与 python data_check/main.py
    from .config import (
        TaskConfig,
        load_dataset_yaml,
        setup_logging,
        CV_YOLOV8_DIR,
    )
except ImportError:  # pragma: no cover
    from config import (  # type: ignore
        TaskConfig,
        load_dataset_yaml,
        setup_logging,
        CV_YOLOV8_DIR,
    )


logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
    ".ppm", ".pgm", ".pbm",
}


# ---------------------------------------------------------------------------
# 1. 数据结构
# ---------------------------------------------------------------------------

@dataclass
class YoloObject:
    """一行 YOLO 标签解析后的中间结果（坐标均为归一化）。"""

    class_id: int
    label: str
    # detect / pose 的框：cx, cy, w, h
    bbox: Optional[Tuple[float, float, float, float]] = None
    # segment 的多边形：[[x, y], ...]
    polygon: Optional[List[Tuple[float, float]]] = None
    # pose 的关键点：[(x, y, v), ...]
    keypoints: Optional[List[Tuple[float, float, float]]] = None


@dataclass
class LabelIssue:
    """一条标签问题，最终写入 label_issues.csv。"""

    split: str
    image: str
    label_file: str
    line: int
    issue: str
    raw_line: str = ""


# ---------------------------------------------------------------------------
# 2. 路径解析
# ---------------------------------------------------------------------------

def _dedupe_paths(paths: Iterable[Path]) -> List[Path]:
    seen = set()
    out: List[Path] = []
    for p in paths:
        try:
            key = str(p.resolve()).lower()
        except Exception:
            key = str(p).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _relative_from_images_component(path: Path) -> Optional[Path]:
    """从路径中截取 ``images/...`` 这一段。

    例如 ``D:/CV_yolov8/datasets/DeepPCB/images/val``
    -> ``images/val``。

    主要用于修正 YAML 中写死的绝对路径与本机不一致的情况。
    """
    parts = list(path.parts)
    for i, part in enumerate(parts):
        if part.lower() == "images":
            return Path(*parts[i:])
    return None


def resolve_dataset_root(
    yaml_path: Path,
    yaml_data: Dict[str, Any],
) -> Path:
    """确定数据集根目录。

    依次尝试：

    1. YAML 的 ``path`` 原值
    2. ``YAML 所在目录 / path``
    3. ``CV_YOLOV8_DIR / path``
    4. 当前工作目录 / path
    5. YAML 所在目录（兜底）

    返回第一个存在的目录。
    """
    yaml_path = Path(yaml_path).resolve()
    raw = yaml_data.get("path")

    candidates: List[Path] = []
    if raw:
        p = Path(str(raw)).expanduser()
        candidates.append(p)
        if not p.is_absolute():
            candidates.extend(
                [
                    yaml_path.parent / p,
                    CV_YOLOV8_DIR / p,
                    Path.cwd() / p,
                ]
            )
        else:
            # 绝对路径但本机不存在时，尝试只保留 images/... 之后的部分
            rel = _relative_from_images_component(p)
            if rel is not None:
                candidates.extend(
                    [
                        yaml_path.parent / rel,
                        CV_YOLOV8_DIR / rel,
                    ]
                )

    candidates.append(yaml_path.parent)

    for c in _dedupe_paths(candidates):
        try:
            if c.exists() and c.is_dir():
                return c.resolve()
        except OSError:
            continue

    logger.warning(
        "无法根据 YAML 的 path=%r 找到数据集根目录，回退到 YAML 所在目录: %s",
        raw,
        yaml_path.parent,
    )
    return yaml_path.parent


def _split_path_candidates(
    root: Path,
    yaml_path: Path,
    split_value: Any,
) -> List[Path]:
    """为 YAML 的 train/val/test 字段生成候选路径。"""
    raw = Path(str(split_value)).expanduser()
    candidates: List[Path] = [raw]

    if not raw.is_absolute():
        candidates.extend(
            [
                root / raw,
                yaml_path.parent / raw,
                CV_YOLOV8_DIR / raw,
                Path.cwd() / raw,
            ]
        )
    else:
        rel = _relative_from_images_component(raw)
        if rel is not None:
            candidates.extend(
                [
                    root / rel,
                    yaml_path.parent / rel,
                    CV_YOLOV8_DIR / rel,
                ]
            )
        # 绝对路径失效时，也尝试只用文件名/最后两级
        candidates.extend(
            [
                root / raw.name,
                root / "images" / raw.name,
            ]
        )

    return _dedupe_paths(candidates)


def resolve_split_source(
    root: Path,
    yaml_path: Path,
    split_value: Any,
) -> Path:
    """找到 split 对应的目录或图片列表文件。"""
    if split_value is None:
        raise ValueError(
            "数据集 YAML 中没有该 split（例如 val）。"
            "请检查 YAML，或用 --split 指定存在的 split。"
        )

    candidates = _split_path_candidates(root, yaml_path, split_value)
    for c in candidates:
        try:
            if c.exists():
                return c.resolve()
        except OSError:
            continue

    raise FileNotFoundError(
        "找不到 split 数据源。已尝试：\n  "
        + "\n  ".join(str(c) for c in candidates)
    )


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def collect_images(source: Path, root: Optional[Path] = None) -> List[Path]:
    """把 split 数据源展开成图片路径列表。

    - 目录：递归收集所有图片后缀
    - ``.txt``：逐行读取，支持绝对/相对路径
    - 单张图片：直接返回
    """
    source = Path(source)
    root = Path(root) if root is not None else source.parent

    if source.is_file():
        if source.suffix.lower() == ".txt":
            images: List[Path] = []
            with open(source, "r", encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    p = Path(line).expanduser()
                    candidates = [p]
                    if not p.is_absolute():
                        candidates.extend(
                            [
                                source.parent / p,
                                root / p,
                                Path.cwd() / p,
                            ]
                        )
                    found = None
                    for c in _dedupe_paths(candidates):
                        if c.is_file() and _is_image_file(c):
                            found = c
                            break
                    if found is None:
                        logger.warning(
                            "%s 第 %d 行的图片不存在或不是图片: %s",
                            source, lineno, line,
                        )
                        continue
                    images.append(found.resolve())
            return _dedupe_paths(images)

        if _is_image_file(source):
            return [source.resolve()]

        raise ValueError(f"不支持的 split 文件类型: {source}")

    if source.is_dir():
        images = [
            p.resolve()
            for p in source.rglob("*")
            if p.is_file() and _is_image_file(p)
        ]
        images.sort(key=lambda p: str(p).lower())
        return images

    raise FileNotFoundError(f"split 数据源不存在: {source}")


def find_label_path(image_path: Path, root: Path) -> Tuple[Path, bool]:
    """根据图片路径推导 YOLO 标签路径。

    返回 ``(label_path, exists)``。即使不存在也返回“最可能”的路径，
    方便把缺失标签写进报告。
    """
    image_path = Path(image_path).resolve()
    root = Path(root).resolve()

    candidates: List[Path] = []

    # 候选 1：root/images/... -> root/labels/...
    try:
        rel = image_path.relative_to(root / "images")
        candidates.append((root / "labels" / rel).with_suffix(".txt"))
    except ValueError:
        pass

    # 候选 2：把路径中的 images 组件替换成 labels
    parts = list(image_path.parts)
    for i, part in enumerate(parts):
        if part.lower() == "images":
            new_parts = parts.copy()
            new_parts[i] = "labels"
            candidates.append(Path(*new_parts).with_suffix(".txt"))
            break

    # 候选 3：同目录同名 .txt
    candidates.append(image_path.with_suffix(".txt"))

    # 候选 4：root/labels/<image 父目录名>/<name>.txt
    candidates.append(
        root / "labels" / image_path.parent.name / image_path.with_suffix(".txt").name
    )

    # 候选 5：image 父目录的父目录下 labels
    candidates.append(
        image_path.parent.parent
        / "labels"
        / image_path.parent.name
        / image_path.with_suffix(".txt").name
    )

    for c in _dedupe_paths(candidates):
        try:
            if c.is_file():
                return c, True
        except OSError:
            continue

    return candidates[0] if candidates else image_path.with_suffix(".txt"), False


# ---------------------------------------------------------------------------
# 3. 图片尺寸
# ---------------------------------------------------------------------------

def get_image_size(image_path: Path) -> Optional[Tuple[int, int]]:
    """读取图片宽高（优先 PIL，只读文件头，速度快）。

    返回 ``(width, height)``；损坏图片返回 ``None``。
    """
    try:
        from PIL import Image
        with Image.open(str(image_path)) as im:
            w, h = im.size
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:
        pass

    # 回退到 cv2（会完整解码）
    try:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 4. YOLO 标签解析
# ---------------------------------------------------------------------------

def _safe_float(value: str, name: str) -> float:
    try:
        v = float(value)
    except Exception as exc:
        raise ValueError(f"{name} 不是数字: {value!r}") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} 不是有限数值: {value!r}")
    return v


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _polygon_area_normalized(points: Sequence[Tuple[float, float]]) -> float:
    """鞋带公式计算归一化多边形面积（仅用于判断退化多边形）。"""
    if len(points) < 3:
        return 0.0
    s = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def parse_label_file(
    label_path: Path,
    task: str,
    class_names: Sequence[str],
    kpt_shape: Optional[Sequence[int]],
    split: str = "",
    image_path: Path | None = None,
    allow_missing: bool = True,
) -> Tuple[List[YoloObject], List[LabelIssue]]:
    """解析一个 YOLO 标签文件，返回对象列表和问题列表。

    这个函数**不会因为单行错误而中断**；所有问题都会记录到 issues。
    """
    label_path = Path(label_path)
    image_path = Path(image_path) if image_path else label_path
    objects: List[YoloObject] = []
    issues: List[LabelIssue] = []

    def add_issue(lineno: int, msg: str, raw: str = "") -> None:
        issues.append(
            LabelIssue(
                split=split,
                image=str(image_path),
                label_file=str(label_path),
                line=lineno,
                issue=msg,
                raw_line=raw,
            )
        )

    if not label_path.is_file():
        if allow_missing:
            add_issue(0, "missing_label_file")
            return objects, issues
        raise FileNotFoundError(f"标签文件不存在: {label_path}")

    try:
        with open(label_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as exc:
        add_issue(0, f"read_error: {exc}")
        return objects, issues

    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split()
        try:
            class_id = int(float(parts[0]))
        except Exception:
            add_issue(lineno, "bad_class_id", line)
            continue

        if class_id < 0 or class_id >= len(class_names):
            add_issue(
                lineno,
                f"class_id_out_of_range: {class_id} (nc={len(class_names)})",
                line,
            )
            continue
        label = class_names[class_id]

        try:
            if task == "detect":
                obj = _parse_detect_row(parts, class_id, label)
            elif task == "segment":
                obj = _parse_segment_row(parts, class_id, label)
            elif task == "pose":
                obj = _parse_pose_row(
                    parts, class_id, label, kpt_shape, len(class_names)
                )
            else:
                raise ValueError(f"未知 task: {task}")
        except Exception as exc:
            add_issue(lineno, f"parse_error: {exc}", line)
            continue

        if obj is not None:
            objects.append(obj)

    return objects, issues


def _parse_detect_row(
    parts: Sequence[str],
    class_id: int,
    label: str,
) -> Optional[YoloObject]:
    if len(parts) != 5:
        raise ValueError(
            f"detect 行应为 5 列（class cx cy w h），实际 {len(parts)} 列"
        )
    cx = _clip01(_safe_float(parts[1], "cx"))
    cy = _clip01(_safe_float(parts[2], "cy"))
    w = _safe_float(parts[3], "w")
    h = _safe_float(parts[4], "h")
    if w <= 0 or h <= 0:
        raise ValueError(f"框宽高必须 > 0，收到 w={w}, h={h}")

    # 以中心点为准，把框裁剪到 [0,1]
    x1 = max(0.0, cx - w / 2.0)
    y1 = max(0.0, cy - h / 2.0)
    x2 = min(1.0, cx + w / 2.0)
    y2 = min(1.0, cy + h / 2.0)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("框裁剪后面积为 0")

    return YoloObject(
        class_id=class_id,
        label=label,
        bbox=((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1),
    )


def _parse_segment_row(
    parts: Sequence[str],
    class_id: int,
    label: str,
) -> Optional[YoloObject]:
    coords = parts[1:]
    if len(coords) < 6 or len(coords) % 2 != 0:
        raise ValueError(
            f"segment 行应为 class + 偶数个坐标（至少 6 个），"
            f"实际 {len(parts)} 列"
        )

    points: List[Tuple[float, float]] = []
    for i in range(0, len(coords), 2):
        x = _clip01(_safe_float(coords[i], f"x{i // 2}"))
        y = _clip01(_safe_float(coords[i + 1], f"y{i // 2}"))
        points.append((x, y))

    if len(points) < 3:
        raise ValueError(f"多边形至少需要 3 个点，实际 {len(points)} 个")

    area = _polygon_area_normalized(points)
    if area <= 1e-12:
        raise ValueError("多边形面积为 0（退化多边形）")

    return YoloObject(
        class_id=class_id,
        label=label,
        polygon=points,
    )


def _parse_pose_row(
    parts: Sequence[str],
    class_id: int,
    label: str,
    kpt_shape: Optional[Sequence[int]],
    num_classes: int,
) -> Optional[YoloObject]:
    if kpt_shape is None:
        # 没有 kpt_shape 时，按 3 元组 (x, y, v) 推断
        if len(parts) < 8 or (len(parts) - 5) % 3 != 0:
            raise ValueError(
                "pose 行格式应为 class cx cy w h (x y v)*K；"
                "YAML 缺少 kpt_shape 且无法从列数推断"
            )
        num_kpts = (len(parts) - 5) // 3
        dims = 3
    else:
        num_kpts = int(kpt_shape[0])
        dims = int(kpt_shape[1]) if len(kpt_shape) > 1 else 3
        if dims not in (2, 3):
            raise ValueError(f"kpt_shape 的维度只能是 2 或 3，收到 {dims}")

    expected = 5 + dims * num_kpts
    if len(parts) != expected:
        raise ValueError(
            f"pose 行应有 5 + {dims}*{num_kpts} = {expected} 列，"
            f"实际 {len(parts)} 列"
        )

    cx = _clip01(_safe_float(parts[1], "cx"))
    cy = _clip01(_safe_float(parts[2], "cy"))
    w = _safe_float(parts[3], "w")
    h = _safe_float(parts[4], "h")
    if w <= 0 or h <= 0:
        raise ValueError(f"框宽高必须 > 0，收到 w={w}, h={h}")

    x1 = max(0.0, cx - w / 2.0)
    y1 = max(0.0, cy - h / 2.0)
    x2 = min(1.0, cx + w / 2.0)
    y2 = min(1.0, cy + h / 2.0)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("框裁剪后面积为 0")

    keypoints: List[Tuple[float, float, float]] = []
    idx = 5
    for k in range(num_kpts):
        x = _safe_float(parts[idx], f"kp{k}.x")
        y = _safe_float(parts[idx + 1], f"kp{k}.y")
        idx += 2
        if dims == 3:
            v = _safe_float(parts[idx], f"kp{k}.v")
            idx += 1
        else:
            v = 2.0  # 没有 visibility 时视为可见

        if v == 0:
            # v=0 表示该关键点未标注；用 NaN 让 FIFTYONE OKS 跳过
            keypoints.append((float("nan"), float("nan"), 0.0))
        else:
            keypoints.append((_clip01(x), _clip01(y), float(v)))

    return YoloObject(
        class_id=class_id,
        label=label,
        bbox=((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1),
        keypoints=keypoints,
    )


# ---------------------------------------------------------------------------
# 5. YoloObject -> FiftyOne 标签
# ---------------------------------------------------------------------------

def _bbox_xywh_to_xywh(bbox_cxcywh: Tuple[float, float, float, float]) -> List[float]:
    cx, cy, w, h = bbox_cxcywh
    return [cx - w / 2.0, cy - h / 2.0, w, h]


def polygon_bbox(points: Sequence[Tuple[float, float]]) -> Optional[List[float]]:
    """由归一化多边形计算归一化 bbox ``[x, y, w, h]``。"""
    xs = [p[0] for p in points if math.isfinite(p[0])]
    ys = [p[1] for p in points if math.isfinite(p[1])]
    if not xs or not ys:
        return None
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def keypoints_bbox(points: Sequence[Sequence[float]]) -> Optional[List[float]]:
    """由关键点计算归一化 bbox。NaN 点会被跳过。"""
    xs = [float(p[0]) for p in points if len(p) >= 2 and math.isfinite(float(p[0]))]
    ys = [float(p[1]) for p in points if len(p) >= 2 and math.isfinite(float(p[1]))]
    if not xs or not ys:
        return None
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def build_ground_truth(
    task: str,
    objects: Sequence[YoloObject],
) -> Tuple[fol.Label, Optional[fol.Detections]]:
    """把解析后的对象转换成 FiftyOne 标签。

    返回 ``(主标签, 辅助框标签)``：

    - detect  : ``(Detections, None)``
    - segment : ``(Polylines, Detections)`` —— 框由多边形计算
    - pose    : ``(Keypoints, Detections)`` —— 框来自 YOLO 行
    """
    if task == "detect":
        detections = [
            fol.Detection(
                label=o.label,
                bounding_box=_bbox_xywh_to_xywh(o.bbox),
            )
            for o in objects
            if o.bbox is not None
        ]
        return fol.Detections(detections=detections), None

    if task == "segment":
        polylines = []
        boxes = []
        for o in objects:
            if not o.polygon:
                continue
            # 注意：Polyline.points 是“多个形状”的列表；每个点必须是
            # [x, y] 的 list（tuple 在部分 FiftyOne 版本里会校验失败）。
            poly_points = [[float(x), float(y)] for x, y in o.polygon]
            polylines.append(
                fol.Polyline(
                    label=o.label,
                    points=[poly_points],
                    closed=True,
                    filled=True,
                )
            )
            bb = polygon_bbox(o.polygon)
            if bb is not None:
                boxes.append(fol.Detection(label=o.label, bounding_box=bb))
        return (
            fol.Polylines(polylines=polylines),
            fol.Detections(detections=boxes),
        )

    if task == "pose":
        keypoints = []
        boxes = []
        for o in objects:
            if not o.keypoints:
                continue
            kp_points = [[float(x), float(y)] for x, y, _v in o.keypoints]
            keypoints.append(
                fol.Keypoint(
                    label=o.label,
                    points=kp_points,
                    # GT 没有模型置信度；confidence 留空
                    confidence=None,
                )
            )
            if o.bbox is not None:
                boxes.append(
                    fol.Detection(
                        label=o.label,
                        bounding_box=_bbox_xywh_to_xywh(o.bbox),
                    )
                )
        return (
            fol.Keypoints(keypoints=keypoints),
            fol.Detections(detections=boxes),
        )

    raise ValueError(f"未知 task: {task}")


# ---------------------------------------------------------------------------
# 6. 数据集创建 / 加载
# ---------------------------------------------------------------------------

DATASET_MARKER = "data_check"


def _field_document_type(dataset: fo.Dataset, field_name: str):
    """返回 EmbeddedDocumentField 的 document_type；不存在返回 None。"""
    schema = dataset.get_field_schema()
    field = schema.get(field_name)
    if field is None:
        return None
    return getattr(field, "document_type", None)


def create_or_load_dataset(config: TaskConfig) -> fo.Dataset:
    """创建或加载本工具专用的 FiftyOne 数据集。

    安全策略
    --------
    - 只有带 ``info["created_by"] == "data_check"`` 标记的数据集才允许
      被复用/删除。
    - 默认数据集名 ``deeppcb_<task>_datacheck`` 与原有 ``deeppcb_yolo``
      隔离。
    - 如果确实要操作已有数据集，必须显式传
      ``--allow-existing-dataset``。
    """
    name = config.resolved_dataset_name
    exists = fo.dataset_exists(name)

    if exists:
        ds = fo.load_dataset(name)
        marker = ds.info.get("created_by", "")
        if marker != DATASET_MARKER and not config.allow_existing_dataset:
            raise RuntimeError(
                f"数据集 {name!r} 已存在，但不是 data_check 创建的"
                f"（created_by={marker!r}）。为避免误删原有分析数据，"
                "默认拒绝操作。\n"
                "解决办法：\n"
                f"  1) 换一个 --dataset-name（推荐），或\n"
                f"  2) 加 --allow-existing-dataset（风险自负），或\n"
                f"  3) 加 --overwrite（会删除该数据集！）"
            )

        if config.overwrite_dataset:
            logger.warning("--overwrite：删除并重建数据集 %s", name)
            fo.delete_dataset(name)
            ds = fo.Dataset(name)
        else:
            old_task = ds.info.get("task")
            if old_task and old_task != config.task:
                raise RuntimeError(
                    f"数据集 {name!r} 的 task={old_task!r}，"
                    f"与本次 --task {config.task!r} 不一致。"
                    "请换 --dataset-name 或 --overwrite。"
                )
            logger.info("加载已存在的数据集: %s", name)
    else:
        ds = fo.Dataset(name)
        logger.info("创建新数据集: %s", name)

    # 关键：FiftyOne 的 Dataset(name) 默认 persistent=False，
    # 不设置的话进程退出后数据集会消失。
    ds.persistent = True

    # 注意：这里不删除已有 split 样本。
    # 是否复用/重建由 load_yolo_dataset() 根据 reload_dataset 决定，
    # 这样 --eval-only / 重跑误差分析不会丢掉 predictions、eval、embeddings。

    # 标记来源
    ds.info["created_by"] = DATASET_MARKER
    ds.info["task"] = config.task
    ds.info["dataset_yaml"] = str(config.dataset_yaml)
    ds.info["label_field"] = config.label_field
    ds.info["pred_field"] = config.pred_field
    ds.info["split"] = config.split
    ds.save()

    return ds


def _clear_split_samples(ds: fo.Dataset, split: str) -> None:
    """删除指定 split 的样本（供内部复用）。"""
    ids = ds.match(F("split") == split).values("id")
    if ids:
        ds.delete_samples(ids)


# ---------------------------------------------------------------------------
# 7. 主加载流程
# ---------------------------------------------------------------------------

def load_yolo_dataset(
    config: TaskConfig,
    overwrite: Optional[bool] = None,
) -> fo.Dataset:
    """把 YOLO 数据集的一个 split 读入 FiftyOne 并返回 Dataset。

    Parameters
    ----------
    config:
        TaskConfig
    overwrite:
        覆盖 ``config.overwrite_dataset``；``None`` 表示使用配置值。
    """
    if overwrite is not None:
        config.overwrite_dataset = bool(overwrite)

    config.validate()
    yaml_data = load_dataset_yaml(config.dataset_yaml)
    class_names: List[str] = list(yaml_data.get("names", []))
    if not class_names:
        raise ValueError(f"YAML 中没有 names: {config.dataset_yaml}")

    kpt_shape = yaml_data.get("kpt_shape")
    split_value = yaml_data.get(config.split)
    root = resolve_dataset_root(config.dataset_yaml, yaml_data)

    logger.info("数据集 YAML : %s", config.dataset_yaml)
    logger.info("数据集根目录: %s", root)
    logger.info("任务        : %s", config.task)
    logger.info("类别        : %s", class_names)

    if config.task == "pose":
        if not kpt_shape:
            logger.warning(
                "pose 任务但 YAML 没有 kpt_shape，将按每行 3 元组 (x,y,v) 推断"
            )
        else:
            logger.info("kpt_shape   : %s", tuple(kpt_shape))
            if (
                config.keypoint_sigmas is not None
                and len(config.keypoint_sigmas) != int(kpt_shape[0])
            ):
                raise ValueError(
                    f"--keypoint-sigmas 长度 {len(config.keypoint_sigmas)} "
                    f"与 kpt_shape[0]={int(kpt_shape[0])} 不一致"
                )
    elif kpt_shape:
        logger.warning("YAML 有 kpt_shape=%s，但 task=%s，将忽略", kpt_shape, config.task)

    source = resolve_split_source(root, config.dataset_yaml, split_value)
    logger.info("split=%s 数据源: %s", config.split, source)

    images = collect_images(source, root=root)
    logger.info("找到 %d 张图片", len(images))
    if config.limit and config.limit > 0:
        logger.warning("--limit=%d：只加载前 %d 张图片，统计结果不完整",
                       config.limit, config.limit)
        images = images[: config.limit]
    if not images:
        raise RuntimeError(f"split={config.split} 没有找到任何图片: {source}")

    # 先创建/加载数据集，避免解析完 1500 张图后才发现数据集冲突
    ds = create_or_load_dataset(config)

    # 默认复用已有 split，保留 predictions / eval / embeddings 等派生字段。
    # 只有 --reload 才重新解析该 split；--overwrite 已在上面删除整个数据集。
    try:
        existing_ids = ds.match(F("split") == config.split).values("id")
    except Exception:
        existing_ids = []

    if existing_ids and not config.reload_dataset and not config.overwrite_dataset:
        schema = ds.get_field_schema()
        if config.label_field not in schema:
            raise RuntimeError(
                f"数据集 {ds.name!r} 已有 split={config.split} 的样本，"
                f"但缺少字段 {config.label_field!r}。请加 --reload 重建该 split，"
                "或换一个 --dataset-name。"
            )
        expected_types = {
            "detect": fol.Detections,
            "segment": fol.Polylines,
            "pose": fol.Keypoints,
        }
        doc_type = _field_document_type(ds, config.label_field)
        expected_type = expected_types[config.task]
        if doc_type is not None and doc_type is not expected_type:
            raise RuntimeError(
                f"字段 {config.label_field!r} 的类型是 {doc_type}，"
                f"但 task={config.task} 期望 {expected_type}。"
                "请换 --dataset-name，或加 --overwrite 重建。"
            )
        # 刷新元信息，保证复用路径下 info 与本次 YAML 一致
        ds.info["classes"] = class_names
        ds.info["kpt_shape"] = list(kpt_shape) if kpt_shape else None
        ds.info["num_samples"] = len(ds)
        ds.info["num_split_samples"] = len(existing_ids)
        ds.save()
        logger.info(
            "复用已有 split=%s 的 %d 个样本（保留 predictions/eval 等字段）；"
            "如需重新解析 YOLO 标签，请加 --reload。",
            config.split, len(existing_ids),
        )
        return ds

    if existing_ids:
        logger.info(
            "重新解析 split=%s：删除 %d 个旧样本",
            config.split, len(existing_ids),
        )
        ds.delete_samples(existing_ids)

    samples: List[fo.Sample] = []
    all_issues: List[LabelIssue] = []
    skipped_corrupt = 0

    for idx, image_path in enumerate(images, 1):
        size = get_image_size(image_path)
        if size is None:
            msg = f"损坏/无法读取的图片: {image_path}"
            logger.warning(msg)
            all_issues.append(
                LabelIssue(
                    split=config.split,
                    image=str(image_path),
                    label_file="",
                    line=0,
                    issue="corrupt_image",
                )
            )
            if config.skip_corrupt_images:
                skipped_corrupt += 1
                continue
            width, height = 0, 0
        else:
            width, height = size

        label_path, label_exists = find_label_path(image_path, root)
        objects, issues = parse_label_file(
            label_path=label_path,
            task=config.task,
            class_names=class_names,
            kpt_shape=kpt_shape,
            split=config.split,
            image_path=image_path,
            allow_missing=config.allow_missing_labels,
        )
        all_issues.extend(issues)

        gt_label, gt_boxes = build_ground_truth(config.task, objects)

        sample = fo.Sample(filepath=str(image_path))
        sample["split"] = config.split
        sample["task"] = config.task
        sample["image_width"] = int(width)
        sample["image_height"] = int(height)
        sample["label_file_exists"] = bool(label_exists)
        sample["num_objects"] = len(objects)
        sample["is_negative"] = len(objects) == 0
        sample["label_error"] = "; ".join(i.issue for i in issues) if issues else ""
        sample[config.label_field] = gt_label
        if gt_boxes is not None:
            sample[config.gt_boxes_field] = gt_boxes
        sample.tags.append(config.split)
        sample.tags.append(config.task)
        samples.append(sample)

        if idx % 200 == 0 or idx == len(images):
            logger.info("已解析 %d / %d 张图片", idx, len(images))

    if not samples:
        raise RuntimeError("没有任何可用样本（所有图片都损坏或被跳过）")

    logger.info("写入 %d 个样本到 FiftyOne 数据集 %s ...", len(samples), ds.name)
    ds.add_samples(samples, progress=False)

    # 再次检查字段类型，给出比 MongoDB 更友好的错误
    expected_types = {
        "detect": (config.label_field, fol.Detections),
        "segment": (config.label_field, fol.Polylines),
        "pose": (config.label_field, fol.Keypoints),
    }
    field_name, expected_type = expected_types[config.task]
    doc_type = _field_document_type(ds, field_name)
    if doc_type is not None and doc_type is not expected_type:
        raise RuntimeError(
            f"字段 {field_name!r} 的类型是 {doc_type}，"
            f"但 task={config.task} 期望 {expected_type}。"
            "请换 --dataset-name 或 --overwrite。"
        )

    # 保存数据集元信息
    ds.info["task"] = config.task
    ds.info["dataset_yaml"] = str(config.dataset_yaml)
    ds.info["classes"] = class_names
    ds.info["kpt_shape"] = list(kpt_shape) if kpt_shape else None
    ds.info["split"] = config.split
    ds.info["num_samples"] = len(ds)
    ds.info["num_split_samples"] = len(samples)
    ds.info["num_label_issues"] = len(all_issues)
    ds.info["skipped_corrupt_images"] = skipped_corrupt
    ds.save()

    # 写 label_issues.csv
    out_dir = config.ensure_dirs()
    issues_path = out_dir / f"label_issues_{config.task}_{config.split}.csv"
    write_label_issues(all_issues, issues_path)

    # 控制台摘要
    num_objects = sum(s["num_objects"] for s in samples)
    num_negative = sum(1 for s in samples if s["is_negative"])
    logger.info("=" * 60)
    logger.info("数据加载完成")
    logger.info("  数据集      : %s", ds.name)
    logger.info("  split       : %s", config.split)
    logger.info("  样本数      : %d", len(samples))
    logger.info("  标注对象数  : %d", num_objects)
    logger.info("  负样本数    : %d", num_negative)
    logger.info("  标签问题数  : %d", len(all_issues))
    logger.info("  跳过坏图数  : %d", skipped_corrupt)
    logger.info("  问题明细    : %s", issues_path)
    logger.info("=" * 60)

    return ds


def write_label_issues(issues: Sequence[LabelIssue], path: Path) -> None:
    """把标签问题写成 CSV。没有问题时也写表头，方便下游读取。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["split", "image", "label_file", "line", "issue", "raw_line"]
        )
        for it in issues:
            writer.writerow(
                [it.split, it.image, it.label_file, it.line, it.issue, it.raw_line]
            )


# ---------------------------------------------------------------------------
# 8. 便捷函数
# ---------------------------------------------------------------------------

def get_split_view(dataset: fo.Dataset, split: str) -> fo.DatasetView:
    """返回某个 split 的视图；``split == "all"`` 时返回全量视图。"""
    if str(split).lower() == "all":
        return dataset.view()
    return dataset.match(F("split") == split)


def count_labels(label_obj: Optional[fol.Label]) -> int:
    """统计一个标签对象里有多少个实例。"""
    if label_obj is None:
        return 0
    if isinstance(label_obj, fol.Detections):
        return len(label_obj.detections)
    if isinstance(label_obj, fol.Polylines):
        return len(label_obj.polylines)
    if isinstance(label_obj, fol.Keypoints):
        return len(label_obj.keypoints)
    return 0


if __name__ == "__main__":  # pragma: no cover
    # 直接运行本文件时，做一个最小自检
    setup_logging("INFO")
    cfg = TaskConfig(task="detect", split="val")
    ds = load_yolo_dataset(cfg)
    print(f"数据集 {ds.name}: {len(ds)} 个样本")
