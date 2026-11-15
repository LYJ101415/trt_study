#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/export_utils.py
==========================

把当前 FiftyOne 视图（通常是某个 split 的 GT）导出成 YOLO 或 COCO 格式。

为什么需要
----------
原 ``check_dataset.py`` 自带 ``export_dataset()``，而 data_check 之前
没有导出能力。本模块补上，并支持 detect / segment / pose：

- ``--export yolo --export-dir <dir>``
- ``--export coco --export-dir <dir>``

只导出 **Ground Truth**，不导出预测；图片默认复制一份，可用
``--no-export-copy-images`` 关闭。

YOLO 输出结构::

    <export_dir>/
    ├── images/<split>/...
    ├── labels/<split>/...
    └── <task>.yaml

COCO 输出结构::

    <export_dir>/
    ├── images/<split>/...          （可选复制）
    └── <task>_<split>.json
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fiftyone as fo
import fiftyone.core.labels as fol
from fiftyone import ViewField as F

try:
    from .config import TaskConfig
    from .raw_data_analysis import get_label_objects, object_bbox
except ImportError:  # pragma: no cover
    from config import TaskConfig  # type: ignore
    from raw_data_analysis import get_label_objects, object_bbox  # type: ignore


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 通用工具
# ---------------------------------------------------------------------------

def _class_list(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    label_field: str = "ground_truth",
) -> List[str]:
    names = dataset.info.get("classes") or []
    if names:
        return [str(n) for n in names]
    counts: Counter = Counter()
    for sample in view.iter_samples(progress=False):
        label_obj = sample.get_field(label_field)
        for obj in get_label_objects(label_obj):
            counts[str(getattr(obj, "label", "unknown"))] += 1
    return [k for k, _ in counts.most_common()]


def _shape_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    s = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _largest_shape(poly: fol.Polyline) -> Optional[List[List[float]]]:
    shapes = [
        [[float(p[0]), float(p[1])] for p in shape]
        for shape in (poly.points or [])
        if len(shape) >= 3
        and all(math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
                for p in shape)
    ]
    if not shapes:
        return None
    return max(shapes, key=_shape_area)


def _keypoint_bbox(points: Sequence[Sequence[float]]) -> Optional[List[float]]:
    xs = [float(p[0]) for p in points if math.isfinite(float(p[0]))]
    ys = [float(p[1]) for p in points if math.isfinite(float(p[1]))]
    if not xs or not ys:
        return None
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def _unique_name(used: set, name: str, sample_id: str) -> str:
    if name.lower() not in used:
        used.add(name.lower())
        return name
    stem, suffix = Path(name).stem, Path(name).suffix
    new = f"{stem}_{sample_id[:8]}{suffix}"
    used.add(new.lower())
    return new


# ---------------------------------------------------------------------------
# 2. YOLO 导出
# ---------------------------------------------------------------------------

def _collect_kpt_num(view: fo.DatasetView, label_field: str) -> Optional[int]:
    for sample in view.iter_samples(progress=False):
        for obj in get_label_objects(sample.get_field(label_field)):
            if isinstance(obj, fol.Keypoint):
                n = len(obj.points or [])
                if n:
                    return n
    return None


def export_yolo(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    out_dir = Path(config.export_dir)
    split = config.export_split or config.split
    images_dir = out_dir / "images" / split
    labels_dir = out_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    name_to_id = {name: i for i, name in enumerate(class_names)}
    kpt_num = _collect_kpt_num(view, config.label_field) if config.task == "pose" else None

    used_names: set = set()
    num_images = 0
    num_objects = 0
    skipped = 0

    for sample in view.iter_samples(progress=False):
        src = Path(sample.filepath)
        image_name = _unique_name(used_names, src.name, str(sample.id))
        if config.export_copy_images:
            try:
                shutil.copy2(src, images_dir / image_name)
            except Exception as exc:
                logger.warning("复制图片失败 %s: %s", src, exc)
        label_lines: List[str] = []
        gt_objects = get_label_objects(sample.get_field(config.label_field))
        # segment/pose 的框单独存了一份；pose 导出时优先用它，保证与原始
        # YOLO 行里的 cx cy w h 一致。
        gt_boxes = get_label_objects(sample.get_field(config.gt_boxes_field))
        # 只有数量一致时才能按下标对齐（个别对象可能缺关键点/框）。
        boxes_aligned = len(gt_boxes) == len(gt_objects)

        for obj_idx, obj in enumerate(gt_objects):
            label = str(getattr(obj, "label", "unknown"))
            cid = name_to_id.get(label)
            if cid is None:
                skipped += 1
                continue

            if config.task == "detect":
                bb = object_bbox(obj)
                if bb is None:
                    skipped += 1
                    continue
                x, y, w, h = bb
                label_lines.append(
                    f"{cid} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}"
                )

            elif config.task == "segment":
                shape = _largest_shape(obj)
                if shape is None:
                    skipped += 1
                    continue
                coords = " ".join(f"{p[0]:.6f} {p[1]:.6f}" for p in shape)
                label_lines.append(f"{cid} {coords}")

            elif config.task == "pose":
                # 优先使用原始 YOLO 行的框（gt_boxes_field 按下标一一对应），
                # 没有时再退回由关键点计算的框。
                bb = None
                if boxes_aligned:
                    bb = object_bbox(gt_boxes[obj_idx])
                if bb is None:
                    bb = object_bbox(obj)
                if bb is None:
                    skipped += 1
                    continue
                x, y, w, h = bb
                parts = [
                    f"{cid} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}"
                ]
                pts = list(obj.points or [])
                if kpt_num:
                    pts = (pts + [[float("nan"), float("nan")]] * kpt_num)[:kpt_num]
                for p in pts:
                    px, py = float(p[0]), float(p[1])
                    if math.isfinite(px) and math.isfinite(py):
                        parts.append(f"{px:.6f} {py:.6f} 2")
                    else:
                        parts.append("0.000000 0.000000 0")
                label_lines.append(" ".join(parts))

        (labels_dir / f"{Path(image_name).stem}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8"
        )
        num_images += 1
        num_objects += len(label_lines)

    # 数据集 YAML
    lines = [
        f"path: {out_dir.as_posix()}",
        f"train: images/{split}",
        f"val: images/{split}",
        f"nc: {len(class_names)}",
        "names:",
    ]
    lines += [f"  - {n}" for n in class_names]
    if config.task == "pose" and kpt_num:
        lines += ["kpt_shape:", f"  - {kpt_num}", "  - 3"]
    yaml_path = out_dir / f"{config.task}.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info("YOLO 导出完成: %d 张图 / %d 个对象 -> %s",
                num_images, num_objects, out_dir)
    return {
        "format": "yolo",
        "dir": str(out_dir),
        "yaml": str(yaml_path),
        "images": num_images,
        "objects": num_objects,
        "skipped": skipped,
        "split": split,
    }


# ---------------------------------------------------------------------------
# 3. COCO 导出
# ---------------------------------------------------------------------------

def export_coco(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    out_dir = Path(config.export_dir)
    split = config.export_split or config.split
    images_dir = out_dir / "images" / split
    images_dir.mkdir(parents=True, exist_ok=True)

    used_names: set = set()
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    ann_id = 1
    num_objects = 0
    skipped = 0

    for img_id, sample in enumerate(view.iter_samples(progress=False), 1):
        src = Path(sample.filepath)
        image_name = _unique_name(used_names, src.name, str(sample.id))
        width = int(sample["image_width"] or 0) if sample.get_field("image_width") else 0
        height = int(sample["image_height"] or 0) if sample.get_field("image_height") else 0
        if width <= 0 or height <= 0:
            skipped += 1
            continue

        if config.export_copy_images:
            try:
                shutil.copy2(src, images_dir / image_name)
            except Exception as exc:
                logger.warning("复制图片失败 %s: %s", src, exc)

        images.append({
            "id": img_id,
            "file_name": image_name,
            "width": width,
            "height": height,
        })

        gt_objects = get_label_objects(sample.get_field(config.label_field))
        gt_boxes = get_label_objects(sample.get_field(config.gt_boxes_field))
        boxes_aligned = len(gt_boxes) == len(gt_objects)
        for obj_idx, obj in enumerate(gt_objects):
            label = str(getattr(obj, "label", "unknown"))
            if label not in class_names:
                skipped += 1
                continue
            cat_id = class_names.index(label) + 1
            bb = None
            if config.task == "pose" and boxes_aligned:
                bb = object_bbox(gt_boxes[obj_idx])
            if bb is None:
                bb = object_bbox(obj)
            if bb is None:
                skipped += 1
                continue
            x, y, w, h = bb
            bbox_px = [x * width, y * height, w * width, h * height]

            ann: Dict[str, Any] = {
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": [round(v, 2) for v in bbox_px],
                "area": round(bbox_px[2] * bbox_px[3], 2),
                "iscrowd": int(getattr(obj, "iscrowd", 0) or 0),
            }

            if config.task == "segment":
                polys: List[List[float]] = []
                for shape in (getattr(obj, "points", None) or []):
                    flat: List[float] = []
                    for p in shape:
                        px, py = float(p[0]), float(p[1])
                        if math.isfinite(px) and math.isfinite(py):
                            flat += [round(px * width, 2), round(py * height, 2)]
                    if len(flat) >= 6:
                        polys.append(flat)
                if not polys:
                    skipped += 1
                    continue
                ann["segmentation"] = polys
                norm_shape = [[
                    [float(p[0]), float(p[1])] for p in shape
                ] for shape in (obj.points or [])]
                area_norm = sum(_shape_area(s) for s in norm_shape)
                ann["area"] = round(area_norm * width * height, 2)

            elif config.task == "pose":
                flat_kp: List[float] = []
                visible = 0
                for p in (obj.points or []):
                    px, py = float(p[0]), float(p[1])
                    if math.isfinite(px) and math.isfinite(py):
                        flat_kp += [round(px * width, 2), round(py * height, 2), 2]
                        visible += 1
                    else:
                        flat_kp += [0.0, 0.0, 0]
                ann["keypoints"] = flat_kp
                ann["num_keypoints"] = visible

            annotations.append(ann)
            ann_id += 1
            num_objects += 1

    coco = {
        "info": {
            "description": f"data_check export ({config.task})",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": i + 1, "name": name, "supercategory": "object"}
            for i, name in enumerate(class_names)
        ],
    }
    json_path = out_dir / f"{config.task}_{split}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)

    logger.info("COCO 导出完成: %d 张图 / %d 个对象 -> %s",
                len(images), num_objects, json_path)
    return {
        "format": "coco",
        "dir": str(out_dir),
        "json": str(json_path),
        "images": len(images),
        "objects": num_objects,
        "skipped": skipped,
        "split": split,
    }


# ---------------------------------------------------------------------------
# 4. 入口
# ---------------------------------------------------------------------------

def export_dataset(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
) -> Dict[str, Any]:
    """按 ``config.export_format`` 导出当前 split 的 GT。"""
    if not config.export_format:
        return {}
    export_view = view
    if config.export_split and config.export_split != config.split:
        export_view = dataset.match(F("split") == config.export_split)
        if len(export_view) == 0:
            raise RuntimeError(
                f"--export-split={config.export_split!r} 没有样本；"
                f"可用 split: {dataset.distinct('split')}"
            )

    class_names = _class_list(dataset, export_view, config.label_field)
    if not class_names:
        raise RuntimeError("数据集中没有类别信息，无法导出")

    if config.export_format == "yolo":
        return export_yolo(dataset, export_view, config, class_names)
    if config.export_format == "coco":
        return export_coco(dataset, export_view, config, class_names)
    raise ValueError(f"未知导出格式: {config.export_format}")
