#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/model_inference_eval.py
==================================

模型推理 + FiftyOne 评估。

支持三种任务
------------
- ``detect`` : YOLO 检测框 -> ``fo.Detections`` -> ``evaluate_detections``
- ``segment``: YOLO 实例 mask -> ``fo.Polylines(filled=True)``
  -> ``evaluate_detections``（多边形几何 IoU，等价于二值 mask IoU）
- ``pose``   : YOLO 关键点 -> ``fo.Keypoints``
  -> ``evaluate_detections``（FiftyOne 原生按 COCO OKS 计算）

重要 API 说明（FiftyOne 1.22.x 实测）
------------------------------------
1. **没有** ``Dataset.evaluate_keypoints``。姿态评估必须用
   ``evaluate_detections`` + ``fo.Keypoints``，它会按 OKS 算 “IoU”。
2. ``evaluate_segmentations`` 只适用于**语义分割**：
   GT/预测都必须是 ``fo.Segmentation``（每个像素是类别 id），
   返回 pixel accuracy / precision / recall。
   YOLOv8 的实例分割是多边形，不是语义 mask；因此实例分割的主评估
   仍然是 ``evaluate_detections``。本文件额外提供可选的
   ``--semantic-eval``：把实例多边形栅格化成语义 mask 后，
   再调用 ``evaluate_segmentations`` 看像素级指标。
3. 实例分割要得到正确的 mask IoU，多边形必须设置
   ``closed=True, filled=True``，并且环境里要装 ``shapely``。
4. 姿态的 ``fo.Keypoint.confidence`` 是**每个关键点一个值**的 list。

推理依赖
--------
模型推理使用 Ultralytics::

    pip install ultralytics

它会自动安装 torch/torchvision。当前 ``fiftyone_env`` 没有安装
ultralytics，所以本文件的推理路径需要在装好依赖的环境里运行。
如果只想分析已有预测，可以用 ``--predictions-json`` 加载 COCO JSON
（例如现有 onnx_fp_fn 流程生成的 detections.json）。
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import fiftyone as fo
import fiftyone.core.labels as fol
from fiftyone import ViewField as F

try:
    from .config import TaskConfig, describe_device, detect_torch_device
except ImportError:  # pragma: no cover
    from config import TaskConfig, describe_device, detect_torch_device  # type: ignore


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 基础工具
# ---------------------------------------------------------------------------

def _to_numpy(value: Any) -> Optional[np.ndarray]:
    """兼容 torch.Tensor / numpy / list。"""
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value)
    except Exception:
        return None


def _names_list(names: Any) -> List[str]:
    """把 list / dict 形式的类别名统一成按 id 排列的 list。"""
    if isinstance(names, dict):
        try:
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        except Exception:
            return [str(v) for v in names.values()]
    if names is None:
        return []
    return [str(n) for n in names]


def _warn_class_mismatch(
    dataset: fo.Dataset,
    pred_names: Any,
    source: str,
) -> None:
    """比较数据集类别与模型/预测 JSON 类别，不一致时给 warning。

    不直接报错：类别顺序不同（name 相同）通常仍能评估；只有名字集合
    不同才会导致系统性 FP/FN，必须提醒。
    """
    gt = _names_list(dataset.info.get("classes") or [])
    pred = _names_list(pred_names)
    if not gt or not pred or gt == pred:
        return

    gt_set, pred_set = set(gt), set(pred)
    missing = [n for n in gt if n not in pred_set]
    extra = [n for n in pred if n not in gt_set]
    if not missing and not extra:
        logger.warning(
            "类别名称相同但顺序不同（%s vs 数据集），评估按名称匹配，通常无影响。",
            source,
        )
        return
    logger.warning(
        "类别不一致（%s）：数据集 %d 类，%s 为 %d 类。\n"
        "  数据集有但 %s 没有: %s\n"
        "  %s 有但数据集没有: %s\n"
        "这会导致这些类别全部计为 FP/FN，请检查训练类别与 YAML/COCO 是否对应。",
        source, len(gt), source, len(pred), source, missing, source, extra,
    )


def _class_name(names: Any, class_id: int) -> str:
    """从 Ultralytics 的 names（dict 或 list）取类别名。"""
    if isinstance(names, dict):
        return str(names.get(int(class_id), names.get(str(class_id), class_id)))
    if isinstance(names, (list, tuple)) and 0 <= int(class_id) < len(names):
        return str(names[int(class_id)])
    return str(class_id)


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _xyxy_to_normalized(
    x1: float, y1: float, x2: float, y2: float,
    img_w: int, img_h: int,
) -> Optional[List[float]]:
    """像素 xyxy -> 归一化 ``[x, y, w, h]``。"""
    if img_w <= 0 or img_h <= 0:
        return None
    x1 = max(0.0, min(float(x1), img_w))
    x2 = max(0.0, min(float(x2), img_w))
    y1 = max(0.0, min(float(y1), img_h))
    y2 = max(0.0, min(float(y2), img_h))
    if x2 <= x1 or y2 <= y1:
        return None
    return [
        x1 / img_w,
        y1 / img_h,
        (x2 - x1) / img_w,
        (y2 - y1) / img_h,
    ]


def _empty_label(task: str) -> fol.Label:
    if task == "detect":
        return fol.Detections()
    if task == "segment":
        return fol.Polylines()
    if task == "pose":
        return fol.Keypoints()
    raise ValueError(f"未知 task: {task}")


def _empty_boxes() -> fol.Detections:
    return fol.Detections()


# ---------------------------------------------------------------------------
# 2. Ultralytics 推理
# ---------------------------------------------------------------------------

def boxes_to_detections(
    boxes: Any,
    names: Any,
    img_w: int,
    img_h: int,
    conf_threshold: float = 0.0,
) -> Tuple[fol.Detections, List[fol.Detection]]:
    """Ultralytics ``Boxes`` -> ``fo.Detections``。"""
    if boxes is None:
        return fol.Detections(), []

    xyxy = _to_numpy(getattr(boxes, "xyxy", None))
    conf = _to_numpy(getattr(boxes, "conf", None))
    cls = _to_numpy(getattr(boxes, "cls", None))
    if xyxy is None or len(xyxy) == 0:
        return fol.Detections(), []

    detections: List[fol.Detection] = []
    for i in range(len(xyxy)):
        score = float(conf[i]) if conf is not None and i < len(conf) else 1.0
        if score < conf_threshold:
            continue
        bb = _xyxy_to_normalized(*xyxy[i][:4], img_w, img_h)
        if bb is None:
            continue
        cid = int(cls[i]) if cls is not None and i < len(cls) else 0
        detections.append(
            fol.Detection(
                label=_class_name(names, cid),
                bounding_box=bb,
                confidence=score,
            )
        )

    return fol.Detections(detections=detections), detections


def masks_to_polylines(
    result: Any,
    names: Any,
    img_w: int,
    img_h: int,
    config: TaskConfig,
) -> Tuple[fol.Polylines, fol.Detections]:
    """Ultralytics 分割结果 -> ``fo.Polylines`` + 辅助 ``fo.Detections``。

    - ``result.masks.xy``：每个实例一个多边形（原图像素坐标）
    - ``result.boxes.cls``：实例类别
    - ``result.boxes.conf``：实例置信度
    """
    boxes = getattr(result, "boxes", None)
    box_obj, _ = boxes_to_detections(
        boxes, names, img_w, img_h, config.conf_threshold
    )

    masks = getattr(result, "masks", None)
    if masks is None:
        return fol.Polylines(), box_obj

    polygons = getattr(masks, "xy", None)
    if polygons is None:
        return fol.Polylines(), box_obj
    if isinstance(polygons, np.ndarray):
        polygons = [polygons]
    if len(polygons) == 0:
        return fol.Polylines(), box_obj

    conf = _to_numpy(getattr(boxes, "conf", None)) if boxes is not None else None
    cls = _to_numpy(getattr(boxes, "cls", None)) if boxes is not None else None

    polylines: List[fol.Polyline] = []
    for i, poly in enumerate(polygons):
        if i >= len(polygons):
            break
        score = float(conf[i]) if conf is not None and i < len(conf) else 1.0
        if score < config.conf_threshold:
            continue

        poly = np.asarray(poly, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] < 2:
            continue

        pts: List[List[float]] = []
        for x, y in poly[:, :2]:
            if not (math.isfinite(float(x)) and math.isfinite(float(y))):
                continue
            pts.append([_clip01(float(x) / img_w), _clip01(float(y) / img_h)])
        if len(pts) < 3:
            continue

        cid = int(cls[i]) if cls is not None and i < len(cls) else 0
        polylines.append(
            fol.Polyline(
                label=_class_name(names, cid),
                points=[pts],
                closed=True,
                filled=True,
                confidence=score,
            )
        )

    return fol.Polylines(polylines=polylines), box_obj


def keypoints_to_fiftyone(
    result: Any,
    names: Any,
    img_w: int,
    img_h: int,
    config: TaskConfig,
) -> Tuple[fol.Keypoints, fol.Detections]:
    """Ultralytics 姿态结果 -> ``fo.Keypoints`` + 辅助 ``fo.Detections``。

    - ``result.keypoints.xy``: ``[N, K, 2]`` 像素坐标
    - ``result.keypoints.conf``: ``[N, K]`` 每个关键点置信度
    - ``result.boxes.cls`` / ``.conf``: 每个实例的类别/置信度
    """
    boxes = getattr(result, "boxes", None)
    box_obj, box_dets = boxes_to_detections(
        boxes, names, img_w, img_h, config.conf_threshold
    )

    kpts = getattr(result, "keypoints", None)
    if kpts is None:
        return fol.Keypoints(), box_obj

    xy = _to_numpy(getattr(kpts, "xy", None))
    kconf = _to_numpy(getattr(kpts, "conf", None))
    if xy is None:
        return fol.Keypoints(), box_obj

    if xy.ndim == 2:
        xy = xy[None, ...]
    if kconf is not None and kconf.ndim == 1:
        kconf = kconf[None, ...]

    box_conf = _to_numpy(getattr(boxes, "conf", None)) if boxes is not None else None
    box_cls = _to_numpy(getattr(boxes, "cls", None)) if boxes is not None else None

    keypoints: List[fol.Keypoint] = []
    for i in range(xy.shape[0]):
        pts: List[List[float]] = []
        confs: List[float] = []
        for j in range(xy.shape[1]):
            x, y = float(xy[i, j, 0]), float(xy[i, j, 1])
            c = (
                float(kconf[i, j])
                if kconf is not None and i < kconf.shape[0] and j < kconf.shape[1]
                else (float(box_conf[i]) if box_conf is not None and i < len(box_conf) else 1.0)
            )
            if (
                not (math.isfinite(x) and math.isfinite(y))
                or c < config.keypoint_conf_threshold
            ):
                # 未检测到的关键点用 NaN，OKS 会跳过
                pts.append([float("nan"), float("nan")])
                confs.append(float(c) if math.isfinite(c) else 0.0)
            else:
                pts.append([_clip01(x / img_w), _clip01(y / img_h)])
                confs.append(float(c))

        cid = int(box_cls[i]) if box_cls is not None and i < len(box_cls) else 0
        keypoints.append(
            fol.Keypoint(
                label=_class_name(names, cid),
                points=pts,
                confidence=confs,
            )
        )

    return fol.Keypoints(keypoints=keypoints), box_obj


def run_ultralytics_inference(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
) -> None:
    """用 Ultralytics YOLO 模型对 ``view`` 中的图片推理，并写回 FiftyOne。

    说明：本函数会 lazy import ``ultralytics``。当前 ``fiftyone_env``
    没有安装它；安装命令见文件头。
    """
    if config.model_path is None:
        raise ValueError("未提供 --model")

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "模型推理需要 ultralytics（以及 torch）。\n"
            f"当前导入失败: {exc}\n\n"
            "安装：\n"
            "    pip install ultralytics\n\n"
            "如果只想分析已有预测，请改用：\n"
            "    --predictions-json <COCO 预测 JSON>"
        ) from exc

    logger.info("加载 YOLO 模型: %s", config.model_path)
    model = YOLO(str(config.model_path))
    _warn_class_mismatch(dataset, getattr(model, "names", None), "模型")

    filepaths = list(view.values("filepath"))
    if not filepaths:
        raise RuntimeError("view 中没有图片")

    path_to_idx = {
        str(Path(p).resolve()).lower(): i for i, p in enumerate(filepaths)
    }
    resolved_device, backend = detect_torch_device(config.device)
    if backend == "cuda":
        logger.info("模型推理使用 GPU: %s", describe_device(config.device))
    elif backend == "mps":
        logger.info("模型推理使用 Apple MPS")
    else:
        logger.info("未检测到 GPU，模型推理使用 CPU")
    device = resolved_device

    logger.info("开始推理: %d 张图片, conf=%.3f, iou=%.3f, imgsz=%d",
                len(filepaths), config.conf_threshold,
                config.iou_threshold, config.imgsz)

    pred_labels: List[fol.Label] = [_empty_label(config.task) for _ in filepaths]
    pred_boxes: List[fol.Detections] = [_empty_boxes() for _ in filepaths]

    try:
        results = model.predict(
            source=filepaths,
            conf=config.conf_threshold,
            iou=config.iou_threshold,
            imgsz=config.imgsz,
            max_det=config.max_det,
            device=device,
            batch=config.batch_size,
            stream=True,
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Ultralytics 推理启动失败: {exc}") from exc

    for i, result in enumerate(results):
        try:
            path = getattr(result, "path", None)
            idx = path_to_idx.get(str(Path(path).resolve()).lower(), i) if path else i
            if idx < 0 or idx >= len(filepaths):
                continue

            # 原图尺寸
            orig_shape = getattr(result, "orig_shape", None)
            if orig_shape is None:
                img = getattr(result, "orig_img", None)
                if img is not None:
                    orig_shape = img.shape[:2]
            if orig_shape is None:
                from PIL import Image
                with Image.open(filepaths[idx]) as im:
                    img_w, img_h = im.size
            else:
                img_h, img_w = int(orig_shape[0]), int(orig_shape[1])

            names = getattr(result, "names", {})

            if config.task == "detect":
                pred_labels[idx], _ = boxes_to_detections(
                    getattr(result, "boxes", None),
                    names, img_w, img_h, config.conf_threshold,
                )
            elif config.task == "segment":
                pred_labels[idx], pred_boxes[idx] = masks_to_polylines(
                    result, names, img_w, img_h, config
                )
            elif config.task == "pose":
                pred_labels[idx], pred_boxes[idx] = keypoints_to_fiftyone(
                    result, names, img_w, img_h, config
                )

            if (i + 1) % 100 == 0:
                logger.info("推理进度 %d / %d", i + 1, len(filepaths))
        except Exception as exc:
            logger.warning("第 %d 张图片推理结果解析失败: %s", i, exc)

    logger.info("推理完成，写回 FiftyOne 字段 ...")
    view.set_values(config.pred_field, pred_labels)
    if config.task in ("segment", "pose"):
        view.set_values(config.pred_boxes_field, pred_boxes)

    num_pred = sum(_count_label(x) for x in pred_labels)
    logger.info(
        "预测写回完成: %d 张图, %d 个预测对象", len(pred_labels), num_pred
    )
    del model


def _count_label(label_obj: fol.Label) -> int:
    if isinstance(label_obj, fol.Detections):
        return len(label_obj.detections)
    if isinstance(label_obj, fol.Polylines):
        return len(label_obj.polylines)
    if isinstance(label_obj, fol.Keypoints):
        return len(label_obj.keypoints)
    return 0


# ---------------------------------------------------------------------------
# 3. 从 COCO JSON 加载预测（无需 ultralytics）
# ---------------------------------------------------------------------------

def _coco_bbox_to_normalized(
    bbox: Sequence[float],
    img_w: int,
    img_h: int,
) -> Optional[List[float]]:
    if len(bbox) != 4 or img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = (float(v) for v in bbox)
    if w <= 0 or h <= 0:
        return None
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(img_w), x + w)
    y2 = min(float(img_h), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1 / img_w, y1 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h]


def _polygon_area_px(points: np.ndarray) -> float:
    if points is None or len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) * 0.5)


def _coco_segmentation_to_polygon(
    segmentation: Any,
    img_h: int,
    img_w: int,
) -> Optional[np.ndarray]:
    """COCO segmentation -> 像素多边形（取面积最大的一个）。

    - list of polygons：每个 polygon 是 ``[x1,y1,x2,y2,...]``
    - RLE dict：用 pycocotools 解码，再 cv2.findContours

    说明：FiftyOne 的 ``Polyline.to_shapely(filled=True)`` 只取
    ``points[0]``，所以这里对多部件 mask 只保留最大轮廓/最大多边形，
    避免多形状评估结果不直观。
    """
    polygons: List[np.ndarray] = []

    if isinstance(segmentation, list):
        for poly in segmentation:
            arr = np.asarray(poly, dtype=np.float64)
            if arr.ndim != 1 or len(arr) < 6:
                continue
            pts = arr.reshape(-1, 2)
            if len(pts) >= 3:
                polygons.append(pts)
    elif isinstance(segmentation, dict):
        try:
            from pycocotools import mask as mask_utils
            rle = segmentation
            # 有些 COCO 文件把 counts 存成 list，pycocotools 需要 bytes/str
            if isinstance(rle.get("counts"), list):
                rle = mask_utils.frPyObjects(rle, img_h, img_w)
                rle = mask_utils.merge(rle)
            mask = mask_utils.decode(rle)
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            for cnt in contours:
                if len(cnt) >= 3:
                    polygons.append(cnt.reshape(-1, 2).astype(np.float64))
        except Exception as exc:
            logger.warning("RLE segmentation 解码失败，跳过: %s", exc)
            return None
    else:
        return None

    if not polygons:
        return None

    return max(polygons, key=_polygon_area_px)


def _coco_anns_to_detections(
    anns: Sequence[Dict[str, Any]],
    cat_name: Dict[int, str],
    img_w: int,
    img_h: int,
    conf_threshold: float,
) -> Tuple[fol.Detections, List[fol.Detection]]:
    dets: List[fol.Detection] = []
    for ann in anns:
        score = float(ann.get("score", 1.0))
        if score < conf_threshold:
            continue
        bb = _coco_bbox_to_normalized(ann.get("bbox", []), img_w, img_h)
        if bb is None:
            continue
        cid = int(ann.get("category_id", -1))
        dets.append(
            fol.Detection(
                label=cat_name.get(cid, str(cid)),
                bounding_box=bb,
                confidence=score,
            )
        )
    return fol.Detections(detections=dets), dets


def _coco_anns_to_polylines(
    anns: Sequence[Dict[str, Any]],
    cat_name: Dict[int, str],
    img_w: int,
    img_h: int,
    conf_threshold: float,
) -> Tuple[fol.Polylines, fol.Detections]:
    polys: List[fol.Polyline] = []
    boxes: List[fol.Detection] = []
    for ann in anns:
        score = float(ann.get("score", 1.0))
        if score < conf_threshold:
            continue
        cid = int(ann.get("category_id", -1))
        label = cat_name.get(cid, str(cid))

        poly = _coco_segmentation_to_polygon(
            ann.get("segmentation"), img_h, img_w
        )
        if poly is not None and len(poly) >= 3:
            pts = [
                [_clip01(float(x) / img_w), _clip01(float(y) / img_h)]
                for x, y in poly
            ]
            polys.append(
                fol.Polyline(
                    label=label,
                    points=[pts],
                    closed=True,
                    filled=True,
                    confidence=score,
                )
            )

        bb = _coco_bbox_to_normalized(ann.get("bbox", []), img_w, img_h)
        if bb is not None:
            boxes.append(
                fol.Detection(label=label, bounding_box=bb, confidence=score)
            )

    return fol.Polylines(polylines=polys), fol.Detections(detections=boxes)


def _coco_anns_to_keypoints(
    anns: Sequence[Dict[str, Any]],
    cat_name: Dict[int, str],
    img_w: int,
    img_h: int,
    conf_threshold: float,
) -> Tuple[fol.Keypoints, fol.Detections]:
    kps_out: List[fol.Keypoint] = []
    boxes: List[fol.Detection] = []
    for ann in anns:
        score = float(ann.get("score", 1.0))
        if score < conf_threshold:
            continue
        cid = int(ann.get("category_id", -1))
        label = cat_name.get(cid, str(cid))

        flat = ann.get("keypoints") or []
        if len(flat) % 3 != 0 or len(flat) < 3:
            continue
        pts: List[List[float]] = []
        confs: List[float] = []
        for i in range(0, len(flat), 3):
            x, y, v = float(flat[i]), float(flat[i + 1]), float(flat[i + 2])
            if v == 0 or not (math.isfinite(x) and math.isfinite(y)):
                pts.append([float("nan"), float("nan")])
                confs.append(0.0)
            else:
                pts.append([_clip01(x / img_w), _clip01(y / img_h)])
                confs.append(score)

        kps_out.append(
            fol.Keypoint(label=label, points=pts, confidence=confs)
        )

        bb = _coco_bbox_to_normalized(ann.get("bbox", []), img_w, img_h)
        if bb is not None:
            boxes.append(
                fol.Detection(label=label, bounding_box=bb, confidence=score)
            )

    return fol.Keypoints(keypoints=kps_out), fol.Detections(detections=boxes)


def load_predictions_from_coco(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
) -> None:
    """从完整 COCO JSON 加载预测，写回 ``config.pred_field``。

    适用于已有 ONNX/COCO 流程，不依赖 ultralytics。
    通过图片 basename 匹配 FiftyOne 样本。
    """
    if config.predictions_json is None:
        raise ValueError("未提供 --predictions-json")

    with open(config.predictions_json, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)

    if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
        raise ValueError(
            "predictions_json 必须是完整 COCO 字典"
            "（包含 images / categories / annotations）"
        )

    cat_name = {
        int(c["id"]): str(c.get("name", c["id"]))
        for c in data.get("categories", [])
    }
    _warn_class_mismatch(
        dataset,
        [cat_name[k] for k in sorted(cat_name)],
        "预测 JSON",
    )

    # basename -> 可能的 COCO image 记录
    by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for im in data["images"]:
        file_name = str(im.get("file_name", ""))
        by_name[Path(file_name).name.lower()].append(im)

    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_img[int(ann.get("image_id", -1))].append(ann)

    filepaths = list(view.values("filepath"))
    matched = 0
    unmatched = 0
    pred_labels: List[fol.Label] = []
    pred_boxes: List[fol.Detections] = []

    for sample, filepath in zip(view.iter_samples(progress=False), filepaths):
        base = Path(filepath).name.lower()
        candidates = by_name.get(base, [])
        if not candidates:
            unmatched += 1
            pred_labels.append(_empty_label(config.task))
            pred_boxes.append(_empty_boxes())
            continue

        im = candidates[0]
        if len(candidates) > 1:
            # 同名文件时，尝试用完整路径匹配
            full = str(Path(filepath).resolve()).lower()
            for c in candidates:
                if str(Path(str(c.get("file_name", ""))).resolve()).lower() == full:
                    im = c
                    break

        matched += 1
        img_w = int(im.get("width") or sample["image_width"] or 0)
        img_h = int(im.get("height") or sample["image_height"] or 0)
        anns = anns_by_img.get(int(im["id"]), [])

        if config.task == "detect":
            label_obj, _ = _coco_anns_to_detections(
                anns, cat_name, img_w, img_h, config.conf_threshold
            )
            box_obj = _empty_boxes()
        elif config.task == "segment":
            label_obj, box_obj = _coco_anns_to_polylines(
                anns, cat_name, img_w, img_h, config.conf_threshold
            )
        elif config.task == "pose":
            label_obj, box_obj = _coco_anns_to_keypoints(
                anns, cat_name, img_w, img_h, config.conf_threshold
            )
        else:
            raise ValueError(f"未知 task: {config.task}")

        pred_labels.append(label_obj)
        pred_boxes.append(box_obj)

    view.set_values(config.pred_field, pred_labels)
    if config.task in ("segment", "pose"):
        view.set_values(config.pred_boxes_field, pred_boxes)

    logger.info(
        "COCO 预测加载完成: 匹配 %d 张, 未匹配 %d 张, 共 %d 个预测对象",
        matched, unmatched, sum(_count_label(x) for x in pred_labels),
    )


# ---------------------------------------------------------------------------
# 4. 评估
# ---------------------------------------------------------------------------

def evaluate_predictions(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
):
    """调用 FiftyOne 评估 API，并打印 / 保存报告。

    - detect / segment / pose 都走 ``evaluate_detections``
    - segment + ``semantic_eval=True`` 额外走 ``evaluate_segmentations``
    """
    schema = view.get_field_schema()
    if config.pred_field not in schema:
        raise RuntimeError(
            f"字段 {config.pred_field!r} 不存在，请先推理或加载预测"
        )

    pred_view = view.match(F(config.pred_field) != None)  # noqa: E711
    if len(pred_view) == 0:
        logger.warning("没有非空预测，跳过评估")
        return None

    kwargs: Dict[str, Any] = {
        "method": "coco",
        "iou": config.iou_threshold,
        "compute_mAP": config.compute_map,
        "classwise": True,
    }
    if config.task == "pose" and config.keypoint_sigmas:
        kwargs["keypoint_sigmas"] = list(config.keypoint_sigmas)
        logger.info("姿态评估使用自定义 keypoint_sigmas: %s",
                    config.keypoint_sigmas)

    if config.task == "segment":
        # Polylines(filled=True) 默认就是多边形几何 IoU；
        # use_masks 只适用于 Detection.mask 字段，这里不需要。
        kwargs["use_boxes"] = False
        logger.info("实例分割评估：使用多边形几何 IoU（等价 mask IoU）")

    logger.info(
        "开始评估: pred=%s, gt=%s, eval_key=%s, task=%s",
        config.pred_field, config.label_field, config.eval_key, config.task,
    )
    results = view.evaluate_detections(
        config.pred_field,
        gt_field=config.label_field,
        eval_key=config.eval_key,
        **kwargs,
    )

    print("\n" + "=" * 70)
    print(f"FiftyOne 评估报告 - {config.task} / {config.split}")
    print("=" * 70)
    try:
        results.print_report()
    except Exception as exc:
        logger.warning("print_report 失败: %s", exc)

    if hasattr(results, "mAP") and callable(getattr(results, "mAP")):
        try:
            print(f"\nmAP@[.5:.95] = {results.mAP():.6f}")
            print(f"mAR@[.5:.95] = {results.mAR():.6f}")
        except Exception as exc:
            logger.warning("读取 mAP/mAR 失败: %s", exc)

    # 保存评估结果 JSON
    out_path = config.run_dir / f"eval_results_{config.task}_{config.split}.json"
    try:
        results.write_json(str(out_path))
        logger.info("评估结果已保存: %s", out_path)
    except Exception as exc:
        logger.warning("保存评估结果 JSON 失败: %s", exc)

    # 打印 sample-level TP/FP/FN 总数
    try:
        tp = int(sum(pred_view.values(f"{config.eval_key}_tp")))
        fp = int(sum(pred_view.values(f"{config.eval_key}_fp")))
        fn = int(sum(pred_view.values(f"{config.eval_key}_fn")))
        print(f"\n总计: TP={tp}, FP={fp}, FN={fn}")
        print(f"Precision={tp / (tp + fp) if tp + fp else 0:.4f}, "
              f"Recall={tp / (tp + fn) if tp + fn else 0:.4f}")
    except Exception as exc:
        logger.warning("统计 TP/FP/FN 失败: %s", exc)

    # 可选：语义分割像素级评估
    if config.task == "segment" and config.semantic_eval:
        try:
            evaluate_semantic_segmentation(view, config)
        except Exception as exc:
            logger.warning("语义分割评估失败（不影响实例评估）: %s", exc)

    return results


def _rasterize_polylines(
    label_obj: Optional[fol.Polylines],
    class_names: Sequence[str],
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """把实例多边形栅格化成语义 mask（0=背景，i+1=第 i 类）。"""
    mask = np.zeros((int(img_h), int(img_w)), dtype=np.uint8)
    if label_obj is None or img_w <= 0 or img_h <= 0:
        return mask

    class_to_idx = {str(name): i + 1 for i, name in enumerate(class_names)}
    for poly in getattr(label_obj, "polylines", []):
        cid = class_to_idx.get(str(poly.label), 0)
        if cid == 0:
            continue
        for shape in (poly.points or []):
            pts = []
            for p in shape:
                try:
                    x = int(round(float(p[0]) * img_w))
                    y = int(round(float(p[1]) * img_h))
                except Exception:
                    continue
                pts.append([x, y])
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32)], int(cid))
    return mask


def evaluate_semantic_segmentation(
    view: fo.DatasetView,
    config: TaskConfig,
):
    """可选的语义分割像素级评估。

    仅 task=segment 时调用。把 GT/预测的实例多边形分别栅格化成
    ``fo.Segmentation``，再调用 ``evaluate_segmentations``。
    """
    class_names = list(view.dataset.info.get("classes", [])) if hasattr(view, "dataset") else []
    if not class_names:
        # 从第一个 GT 标签里收集类别
        names = set()
        for sample in view.iter_samples(progress=False):
            for obj in getattr(sample[config.label_field], "polylines", []):
                names.add(str(obj.label))
        class_names = sorted(names)

    mask_targets = {0: "background"}
    for i, name in enumerate(class_names, 1):
        mask_targets[i] = str(name)

    gt_masks: List[fo.Segmentation] = []
    pred_masks: List[fo.Segmentation] = []
    for sample in view.iter_samples(progress=False):
        img_w = int(sample["image_width"] or 0)
        img_h = int(sample["image_height"] or 0)
        gt_masks.append(
            fo.Segmentation(
                mask=_rasterize_polylines(
                    sample[config.label_field], class_names, img_w, img_h
                )
            )
        )
        pred_masks.append(
            fo.Segmentation(
                mask=_rasterize_polylines(
                    sample[config.pred_field], class_names, img_w, img_h
                )
            )
        )

    view.set_values(config.semantic_gt_field, gt_masks)
    view.set_values(config.semantic_pred_field, pred_masks)

    results = view.evaluate_segmentations(
        config.semantic_pred_field,
        gt_field=config.semantic_gt_field,
        eval_key="sem_eval",
        mask_targets=mask_targets,
    )
    print("\n" + "=" * 70)
    print("语义分割像素级评估（由实例多边形栅格化）")
    print("=" * 70)
    try:
        results.print_report()
        print("metrics:", results.metrics())
    except Exception as exc:
        logger.warning("语义分割报告打印失败: %s", exc)

    out_path = config.run_dir / f"semantic_eval_{config.task}_{config.split}.json"
    try:
        results.write_json(str(out_path))
        logger.info("语义分割评估结果已保存: %s", out_path)
    except Exception as exc:
        logger.warning("保存语义分割评估 JSON 失败: %s", exc)

    return results


# ---------------------------------------------------------------------------
# 5. 顶层入口
# ---------------------------------------------------------------------------

def run_model_eval(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
):
    """根据配置选择推理/加载预测，然后评估。"""
    if config.model_path is not None:
        run_ultralytics_inference(dataset, view, config)
    elif config.predictions_json is not None:
        load_predictions_from_coco(dataset, view, config)
    elif config.eval_only:
        schema = view.get_field_schema()
        if config.pred_field not in schema:
            raise RuntimeError(
                "--eval-only 但数据集中没有预测字段 "
                f"{config.pred_field!r}；请先推理或加载预测"
            )
        logger.info("--eval-only：使用数据集中已有的预测字段 %s", config.pred_field)
    else:
        logger.warning("未提供模型/预测，也没有 --eval-only，跳过模型评估")
        return None

    return evaluate_predictions(dataset, view, config)
