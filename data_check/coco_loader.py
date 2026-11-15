#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/coco_loader.py
=========================

直接读取 **COCO 标注 JSON** 作为 Ground Truth，不再要求先转成 YOLO。

为什么需要
----------
原有的 ``data_check`` 只认 YOLO txt；COCO 数据必须先跑
``coco_to_yolo.py``。转换过程中会丢失/简化一些信息：

- multi-polygon 实例被压成一个最大多边形
- RLE 分割被轮廓近似
- ``iscrowd`` / ``ignore`` 语义丢失
- 零关键点标注可能被丢弃

本模块直接在 FiftyOne 里重建 GT，detect / segment / pose 都支持：

- detect : ``fo.Detections``（bbox）
- segment: ``fo.Polylines(filled=True)``（保留多 polygon 和 RLE）
- pose   : ``fo.Keypoints``（保留 v=0 为 NaN）

生成的数据集字段与 ``data_loader.load_yolo_dataset`` 一致，因此后续
模型评估、FP/FN 分析、嵌入聚类、App 视图都可以直接复用。

输出
----
- ``coco_gt_issues_<task>_<split>.csv``：COCO 导入过程中的问题
  （图片不存在、crowd 跳过、segmentation 缺失等）。
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import fiftyone as fo
import fiftyone.core.labels as fol
from fiftyone import ViewField as F

try:
    from .config import TaskConfig
    from .data_loader import (
        create_or_load_dataset,
        get_image_size,
        _field_document_type,
    )
except ImportError:  # pragma: no cover
    from config import TaskConfig  # type: ignore
    from data_loader import (  # type: ignore
        create_or_load_dataset,
        get_image_size,
        _field_document_type,
    )


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 工具
# ---------------------------------------------------------------------------

def _clip01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except Exception:
        return False


def _normalize_bbox(
    bbox: Sequence[float],
    width: int,
    height: int,
) -> Optional[List[float]]:
    """COCO ``[x, y, w, h]`` 像素 -> FiftyOne 归一化 ``[x, y, w, h]``。"""
    if width <= 0 or height <= 0:
        return None
    try:
        x, y, w, h = (float(v) for v in bbox[:4])
    except Exception:
        return None
    if not all(_finite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    x1 = _clip01(x / width)
    y1 = _clip01(y / height)
    x2 = _clip01((x + w) / width)
    y2 = _clip01((y + h) / height)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def _polygon_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    s = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _polygon_to_normalized(
    flat: Sequence[float],
    width: int,
    height: int,
) -> Optional[List[List[float]]]:
    """COCO 扁平多边形 -> 归一化点列表。"""
    if width <= 0 or height <= 0 or len(flat) < 6 or len(flat) % 2 != 0:
        return None
    pts: List[List[float]] = []
    for i in range(0, len(flat), 2):
        x, y = float(flat[i]), float(flat[i + 1])
        if not (_finite(x) and _finite(y)):
            return None
        pts.append([_clip01(x / width), _clip01(y / height)])
    if _polygon_area(pts) <= 1e-12:
        return None
    return pts


def _rle_to_polygons(
    seg: Dict[str, Any],
    width: int,
    height: int,
) -> List[List[List[float]]]:
    """COCO RLE -> 归一化多边形列表（每个实例可含多个轮廓）。"""
    try:
        from pycocotools import mask as mask_utils
        import cv2
    except Exception as exc:
        logger.warning("RLE 分割需要 pycocotools + opencv: %s", exc)
        return []

    try:
        counts = seg.get("counts")
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(seg, height, width)
        else:
            rle = seg
        mask = mask_utils.decode(rle)
    except Exception as exc:
        logger.warning("RLE 解码失败: %s", exc)
        return []

    if mask.ndim == 3:
        # 极少见：多通道 mask
        mask = mask[:, :, 0]

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    out: List[List[List[float]]] = []
    for cnt in contours:
        if cnt is None or len(cnt) < 3:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.01 * peri, True)
        pts = [
            [_clip01(float(p[0][0]) / width), _clip01(float(p[0][1]) / height)]
            for p in approx
        ]
        if len(pts) >= 3 and _polygon_area(pts) > 1e-12:
            out.append(pts)
    return out


def _segmentation_to_shapes(
    seg: Any,
    width: int,
    height: int,
    bbox: Sequence[float],
) -> List[List[List[float]]]:
    """COCO segmentation -> Polyline 的 ``points``（多个形状）。"""
    shapes: List[List[List[float]]] = []

    if isinstance(seg, list) and seg and isinstance(seg[0], (list, tuple)):
        for flat in seg:
            pts = _polygon_to_normalized(flat, width, height)
            if pts:
                shapes.append(pts)
    elif isinstance(seg, dict) and seg.get("counts") is not None:
        shapes = _rle_to_polygons(seg, width, height)

    if not shapes:
        # 没有可用分割时退化为 bbox 矩形，保证样本仍有 GT
        bb = _normalize_bbox(bbox, width, height)
        if bb is not None:
            x, y, w, h = bb
            shapes = [[
                [x, y], [x + w, y], [x + w, y + h], [x, y + h],
            ]]
    return shapes


def _keypoints_to_points(
    flat: Sequence[float],
    width: int,
    height: int,
) -> Tuple[List[List[float]], int]:
    """COCO ``[x,y,v,...]``（像素坐标）-> FiftyOne Keypoint points（归一化）。

    返回 ``(points, 可见点数)``；``v<=0`` 写成 NaN，OKS 会自动跳过。
    """
    points: List[List[float]] = []
    visible = 0
    for i in range(0, len(flat) - 2, 3):
        x, y, v = float(flat[i]), float(flat[i + 1]), float(flat[i + 2])
        if v <= 0 or not (_finite(x) and _finite(y)):
            points.append([float("nan"), float("nan")])
        else:
            points.append([
                _clip01(x / width) if width > 0 else 0.0,
                _clip01(y / height) if height > 0 else 0.0,
            ])
            visible += 1
    return points, visible


# ---------------------------------------------------------------------------
# 2. 图片路径解析
# ---------------------------------------------------------------------------

def _resolve_image_path(
    file_name: str,
    coco_images: Optional[Path],
    ann_path: Path,
) -> Optional[Path]:
    raw = Path(str(file_name))
    candidates: List[Path] = []

    if raw.is_absolute():
        candidates.append(raw)
    if coco_images is not None:
        candidates.extend([
            Path(coco_images) / raw,
            Path(coco_images) / raw.name,
        ])
    candidates.extend([
        ann_path.parent / raw,
        ann_path.parent.parent / raw,
        ann_path.parent.parent / raw.name,
        ann_path.parent / raw.name,
    ])

    seen = set()
    for c in candidates:
        key = str(c).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if c.is_file():
                return c.resolve()
        except OSError:
            continue
    return None


# ---------------------------------------------------------------------------
# 3. 主加载流程
# ---------------------------------------------------------------------------

def load_coco_dataset(config: TaskConfig) -> fo.Dataset:
    """把 COCO 标注加载成 FiftyOne 数据集（三种任务通用）。"""
    config.validate()
    ann_path = Path(config.coco_ann)
    logger.info("加载 COCO annotation: %s", ann_path)
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images: List[Dict[str, Any]] = list(coco.get("images", []) or [])
    anns: List[Dict[str, Any]] = list(coco.get("annotations", []) or [])
    cats: List[Dict[str, Any]] = list(coco.get("categories", []) or [])

    if not images:
        raise RuntimeError(f"COCO annotation 中没有 images: {ann_path}")
    if not cats:
        raise RuntimeError(f"COCO annotation 中没有 categories: {ann_path}")

    cats_sorted = sorted(cats, key=lambda c: int(c.get("id", -1)))
    cat_id_to_name = {
        int(c["id"]): str(c.get("name", c["id"])) for c in cats_sorted
    }
    class_names = [cat_id_to_name[int(c["id"])] for c in cats_sorted]

    # 姿态关键点数量
    kpt_num: Optional[int] = None
    if config.task == "pose":
        for a in anns:
            kp = a.get("keypoints")
            if kp:
                kpt_num = len(kp) // 3
                break
        if kpt_num is None and cats[0].get("keypoints"):
            kpt_num = len(cats[0]["keypoints"])
        if kpt_num is None:
            raise RuntimeError(
                "pose 任务需要 keypoints，但 COCO 文件中找不到任何关键点"
            )
        if config.keypoint_sigmas is not None and len(config.keypoint_sigmas) != kpt_num:
            raise ValueError(
                f"--keypoint-sigmas 长度 {len(config.keypoint_sigmas)} "
                f"与 COCO 关键点数 {kpt_num} 不一致"
            )
        logger.info("COCO pose: %d 个关键点", kpt_num)

    # 按 image_id 分组
    by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in anns:
        try:
            by_image[int(a.get("image_id", -1))].append(a)
        except Exception:
            continue

    images = sorted(images, key=lambda im: int(im.get("id", 0)))
    if config.limit and config.limit > 0:
        logger.warning("--limit=%d：只加载前 %d 张 COCO 图片", config.limit, config.limit)
        images = images[: config.limit]

    ds = create_or_load_dataset(config)

    try:
        existing_ids = ds.match(F("split") == config.split).values("id")
    except Exception:
        existing_ids = []

    if existing_ids and not config.reload_dataset and not config.overwrite_dataset:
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
        ds.info["classes"] = class_names
        ds.info["coco_ann"] = str(ann_path)
        ds.info["num_samples"] = len(ds)
        ds.info["num_split_samples"] = len(existing_ids)
        ds.save()
        logger.info(
            "复用已有 split=%s 的 %d 个样本（保留 predictions/eval 等字段）；"
            "如需重新解析 COCO 标注，请加 --reload。",
            config.split, len(existing_ids),
        )
        return ds

    if existing_ids:
        logger.info("重新解析 split=%s：删除 %d 个旧样本", config.split, len(existing_ids))
        ds.delete_samples(existing_ids)

    issues: List[Dict[str, Any]] = []
    samples: List[fo.Sample] = []
    counts: Counter = Counter()

    for idx, im in enumerate(images, 1):
        file_name = str(im.get("file_name", ""))
        image_path = _resolve_image_path(file_name, config.coco_images, ann_path)
        if image_path is None:
            issues.append({
                "split": config.split,
                "image": file_name,
                "issue": "missing_image_file",
                "detail": f"coco_images={config.coco_images}",
            })
            counts["missing_image"] += 1
            continue

        width = int(im.get("width", 0) or 0)
        height = int(im.get("height", 0) or 0)
        if width <= 0 or height <= 0:
            size = get_image_size(image_path)
            if size is None:
                issues.append({
                    "split": config.split,
                    "image": file_name,
                    "issue": "corrupt_image",
                    "detail": str(image_path),
                })
                counts["corrupt_image"] += 1
                if config.skip_corrupt_images:
                    continue
                width = height = 0
            else:
                width, height = size

        image_id = int(im.get("id", -1))
        anns_i = by_image.get(image_id, [])

        detections: List[fol.Detection] = []
        polylines: List[fol.Polyline] = []
        keypoints: List[fol.Keypoint] = []
        boxes: List[fol.Detection] = []

        for a in anns_i:
            iscrowd = int(a.get("iscrowd", 0))
            if iscrowd == 1 and not config.coco_include_crowd:
                counts["skipped_crowd"] += 1
                continue

            cid = int(a.get("category_id", -1))
            if cid not in cat_id_to_name:
                issues.append({
                    "split": config.split,
                    "image": file_name,
                    "issue": "unknown_category_id",
                    "detail": f"category_id={cid}, annotation_id={a.get('id')}",
                })
                counts["unknown_category"] += 1
                continue
            label = cat_id_to_name[cid]

            bbox = a.get("bbox") or []
            bb_norm = _normalize_bbox(bbox, width, height)

            if config.task == "detect":
                if bb_norm is None:
                    issues.append({
                        "split": config.split,
                        "image": file_name,
                        "issue": "bad_bbox",
                        "detail": f"annotation_id={a.get('id')}",
                    })
                    counts["bad_bbox"] += 1
                    continue
                detections.append(fol.Detection(
                    label=label,
                    bounding_box=bb_norm,
                    iscrowd=iscrowd,
                ))

            elif config.task == "segment":
                seg = a.get("segmentation")
                if not seg:
                    issues.append({
                        "split": config.split,
                        "image": file_name,
                        "issue": "missing_segmentation",
                        "detail": f"annotation_id={a.get('id')}",
                    })
                    counts["missing_segmentation"] += 1
                shapes = _segmentation_to_shapes(seg, width, height, bbox)
                if not shapes:
                    issues.append({
                        "split": config.split,
                        "image": file_name,
                        "issue": "empty_segmentation",
                        "detail": f"annotation_id={a.get('id')}",
                    })
                    counts["empty_segmentation"] += 1
                    continue
                polylines.append(fol.Polyline(
                    label=label,
                    points=shapes,
                    closed=True,
                    filled=True,
                    iscrowd=iscrowd,
                ))
                if bb_norm is not None:
                    boxes.append(fol.Detection(
                        label=label, bounding_box=bb_norm, iscrowd=iscrowd
                    ))

            elif config.task == "pose":
                kp = a.get("keypoints")
                if not kp:
                    issues.append({
                        "split": config.split,
                        "image": file_name,
                        "issue": "missing_keypoints",
                        "detail": f"annotation_id={a.get('id')}",
                    })
                    counts["missing_keypoints"] += 1
                    continue
                num_keypoints = int(a.get("num_keypoints", 0) or 0)
                pts, visible = _keypoints_to_points(kp, width, height)
                if visible == 0:
                    counts["zero_keypoint"] += 1
                    if config.coco_skip_zero_keypoints:
                        counts["skipped_zero_keypoint"] += 1
                        continue
                keypoints.append(fol.Keypoint(
                    label=label,
                    points=pts,
                ))
                if bb_norm is not None:
                    boxes.append(fol.Detection(
                        label=label, bounding_box=bb_norm, iscrowd=iscrowd
                    ))

        if config.task == "detect":
            gt_label: fol.Label = fol.Detections(detections=detections)
            gt_boxes = None
            n_obj = len(detections)
        elif config.task == "segment":
            gt_label = fol.Polylines(polylines=polylines)
            gt_boxes = fol.Detections(detections=boxes)
            n_obj = len(polylines)
        else:
            gt_label = fol.Keypoints(keypoints=keypoints)
            gt_boxes = fol.Detections(detections=boxes)
            n_obj = len(keypoints)

        sample = fo.Sample(filepath=str(image_path))
        sample["split"] = config.split
        sample["task"] = config.task
        sample["image_width"] = int(width)
        sample["image_height"] = int(height)
        sample["label_file_exists"] = True
        sample["num_objects"] = int(n_obj)
        sample["is_negative"] = n_obj == 0
        sample["label_error"] = ""
        sample[config.label_field] = gt_label
        if gt_boxes is not None:
            sample[config.gt_boxes_field] = gt_boxes
        sample.tags.append(config.split)
        sample.tags.append(config.task)
        samples.append(sample)

        if idx % 500 == 0 or idx == len(images):
            logger.info("已导入 %d / %d 张 COCO 图片", idx, len(images))

    if not samples:
        raise RuntimeError("没有任何可用样本（图片缺失或全部被跳过）")

    logger.info("写入 %d 个样本到 FiftyOne 数据集 %s ...", len(samples), ds.name)
    ds.add_samples(samples, progress=False)

    ds.info["task"] = config.task
    ds.info["coco_ann"] = str(ann_path)
    ds.info["coco_images"] = str(config.coco_images) if config.coco_images else ""
    ds.info["classes"] = class_names
    ds.info["kpt_shape"] = [kpt_num, 3] if kpt_num else None
    ds.info["split"] = config.split
    ds.info["num_samples"] = len(ds)
    ds.info["num_split_samples"] = len(samples)
    ds.info["num_label_issues"] = len(issues)
    ds.save()

    # 写 COCO 导入问题
    issue_path = config.run_dir / f"coco_gt_issues_{config.task}_{config.split}.csv"
    issue_path.parent.mkdir(parents=True, exist_ok=True)
    with open(issue_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image", "issue", "detail"])
        for it in issues:
            writer.writerow([it["split"], it["image"], it["issue"], it["detail"]])

    num_objects = sum(s["num_objects"] for s in samples)
    num_negative = sum(1 for s in samples if s["is_negative"])
    logger.info("=" * 60)
    logger.info("COCO 数据加载完成")
    logger.info("  数据集      : %s", ds.name)
    logger.info("  split       : %s", config.split)
    logger.info("  样本数      : %d", len(samples))
    logger.info("  标注对象数  : %d", num_objects)
    logger.info("  负样本数    : %d", num_negative)
    logger.info("  跳过 crowd  : %d", counts.get("skipped_crowd", 0))
    logger.info("  跳过零关键点: %d", counts.get("skipped_zero_keypoint", 0))
    logger.info("  导入问题数  : %d", len(issues))
    logger.info("  问题明细    : %s", issue_path)
    logger.info("=" * 60)

    return ds
