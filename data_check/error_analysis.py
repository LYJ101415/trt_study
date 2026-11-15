#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/error_analysis.py
============================

基于 FiftyOne 官方评估结果的误检（FP）/ 漏检（FN）深度分析。

核心流程
--------
1. 读取 ``evaluate_detections`` 写入的字段：

   - 样本级：``<eval_key>_tp / _fp / _fn``
   - 对象级：``object.<eval_key>``（"tp" / "fp" / "fn"）
              ``object.<eval_key>_id``（匹配对象 id）
              ``object.<eval_key>_iou``（匹配 IoU / OKS）

2. 用 ``filter_labels`` 做**标签级**筛选：

   .. code-block:: python

       view.filter_labels(
           "predictions",
           F("eval") == "fp",
           only_matches=False,
       )

   注意 ``only_matches=False``：没有匹配标签的样本仍保留（标签变空），
   这样样本级视图数量不会因为过滤而消失。

3. 输出三张 CSV：

   - ``per_detection_*``：逐预测/逐 GT 明细
   - ``per_image_*``：逐图 TP/FP/FN、错误类型、置信度
   - ``per_class_*``：逐类 P/R/F1、错误类型

4. 保存常用视图，便于在 App 左侧直接点选：

   - ``<task>_fp_<split>``       ：有 FP 的图片
   - ``<task>_fn_<split>``       ：有 FN 的图片
   - ``<task>_errors_<split>``   ：有 FP 或 FN 的图片
   - ``<task>_fp_only_<split>``  ：只显示 FP 预测框/多边形/关键点
   - ``<task>_fn_only_<split>``  ：只显示 FN 的 GT
   - ``<task>_errors_only_<split>``：FP 预测 + FN GT 同时显示

错误类型定义
------------
- FP：

  - ``duplicate``：同类别 GT 已被别的更高分预测匹配（重复检测）
  - ``localization``：同类别 GT 有重叠，但 IoU 在
    ``loc_iou_threshold`` 与 ``iou_threshold`` 之间（定位偏差）
  - ``class_confusion``：与不同类别 GT 的 IoU >= 阈值（类别混淆）
  - ``background``：与任何 GT 都没有足够重叠（背景误检）

- FN：

  - ``small_object``：GT 面积 < ``small_area_px``
  - ``missed``：非小目标漏检

姿态任务说明
------------
FiftyOne 对 ``fo.Keypoints`` 用 OKS 做评估，``eval_iou`` 实际是 OKS。
本文件的 FP/FN 状态来自关键点字段；FP/FN 的“定位误差”细分使用
关键点 bbox 的 IoU 作为近似（因为 OKS 已用于匹配本身）。
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import fiftyone as fo
import fiftyone.core.labels as fol
from fiftyone import ViewField as F

try:
    from .config import TaskConfig
    from .raw_data_analysis import (
        get_label_objects,
        object_bbox,
        object_area_px,
    )
except ImportError:  # pragma: no cover
    from config import TaskConfig  # type: ignore
    from raw_data_analysis import (  # type: ignore
        get_label_objects,
        object_bbox,
        object_area_px,
    )


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 几何 / 状态辅助
# ---------------------------------------------------------------------------

def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """归一化 xywh bbox IoU。"""
    if a is None or b is None or len(a) != 4 or len(b) != 4:
        return 0.0
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    inter = (x2 - x1) * (y2 - y1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _polyline_to_mask(
    poly: fol.Polyline,
    img_w: int,
    img_h: int,
) -> Optional[np.ndarray]:
    """把一条 Polyline 的所有形状栅格化成二值 mask（bool）。"""
    if img_w <= 0 or img_h <= 0:
        return None
    mask = np.zeros((int(img_h), int(img_w)), dtype=np.uint8)
    drew = False
    for shape in (poly.points or []):
        pts = []
        for p in shape:
            if len(p) < 2:
                continue
            try:
                x = int(round(float(p[0]) * img_w))
                y = int(round(float(p[1]) * img_h))
            except Exception:
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append([x, y])
        if len(pts) >= 3:
            cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32)], 1)
            drew = True
    if not drew:
        return None
    return mask.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def object_iou(
    pred_obj: fol.Label,
    gt_obj: fol.Label,
    task: str,
    img_w: int,
    img_h: int,
) -> float:
    """预测/GT 的匹配相似度（用于 FP 细分，不是 FiftyOne 的 eval_iou）。

    - detect: bbox IoU
    - segment: 栅格化多边形 mask IoU
    - pose: 关键点 bbox IoU（OKS 已用于主评估）
    """
    if task == "segment":
        if isinstance(pred_obj, fol.Polyline) and isinstance(gt_obj, fol.Polyline):
            pm = _polyline_to_mask(pred_obj, img_w, img_h)
            gm = _polyline_to_mask(gt_obj, img_w, img_h)
            return mask_iou(pm, gm)

    return bbox_iou(object_bbox(pred_obj), object_bbox(gt_obj))


def _confidence(obj: fol.Label) -> Optional[float]:
    c = getattr(obj, "confidence", None)
    if c is None:
        return None
    if isinstance(c, (list, tuple)):
        vals = [float(v) for v in c if v is not None and math.isfinite(float(v))]
        return float(np.mean(vals)) if vals else None
    try:
        return float(c)
    except Exception:
        return None


def _valid_keypoints(obj: fol.Label) -> int:
    if not isinstance(obj, fol.Keypoint):
        return 0
    count = 0
    for p in (obj.points or []):
        if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1])):
            count += 1
    return count


def classify_fp(
    pred_obj: fol.Label,
    gt_objs: Sequence[fol.Label],
    task: str,
    config: TaskConfig,
    img_w: int,
    img_h: int,
) -> str:
    """把 FP 归因为 duplicate / localization / class_confusion / background。"""
    if not gt_objs:
        return "background"

    same: List[Tuple[float, fol.Label]] = []
    diff: List[Tuple[float, fol.Label]] = []
    for gt in gt_objs:
        iou = object_iou(pred_obj, gt, task, img_w, img_h)
        if getattr(gt, "label", None) == getattr(pred_obj, "label", None):
            same.append((iou, gt))
        else:
            diff.append((iou, gt))

    best_same, best_same_gt = max(same, default=(0.0, None), key=lambda x: x[0])
    best_diff, _ = max(diff, default=(0.0, None), key=lambda x: x[0])

    if best_same >= config.iou_threshold:
        # 同类别且有高 IoU，但仍被判 FP：通常是该 GT 已匹配给更高分预测
        return "duplicate"
    if best_same >= config.loc_iou_threshold:
        return "localization"
    if best_diff >= config.iou_threshold:
        return "class_confusion"
    return "background"


def classify_fn(
    gt_obj: fol.Label,
    config: TaskConfig,
    img_w: int,
    img_h: int,
) -> str:
    area = object_area_px(gt_obj, img_w, img_h)
    if area < config.small_area_px:
        return "small_object"
    return "missed"


def _fields_for_task(config: TaskConfig) -> Tuple[str, str]:
    """FP/FN 明细使用的预测/GT 字段。"""
    return config.pred_field, config.label_field


def _check_eval_fields(view: fo.DatasetView, eval_key: str) -> None:
    schema = view.get_field_schema()
    needed = [f"{eval_key}_tp", f"{eval_key}_fp", f"{eval_key}_fn"]
    missing = [f for f in needed if f not in schema]
    if missing:
        raise RuntimeError(
            f"缺少评估字段 {missing}。请先运行 model_inference_eval / "
            "evaluate_detections，或加 --eval-only。"
        )


# ---------------------------------------------------------------------------
# 2. 逐图 / 逐类 / 逐对象统计
# ---------------------------------------------------------------------------

def compute_error_distribution(
    view: fo.DatasetView,
    dataset: fo.Dataset,
    config: TaskConfig,
) -> Dict[str, Any]:
    """计算 FP/FN 分布，并写 CSV / JSON。"""
    _check_eval_fields(view, config.eval_key)
    pred_field, gt_field = _fields_for_task(config)
    out_dir = config.ensure_dirs()

    per_image_rows: List[Dict[str, Any]] = []
    per_object_rows: List[Dict[str, Any]] = []

    # 全局计数
    gt_class_counts: Counter = Counter()
    pred_class_counts: Counter = Counter()
    tp_class: Counter = Counter()
    fp_class: Counter = Counter()
    fn_class: Counter = Counter()
    fp_type_global: Counter = Counter()
    fn_type_global: Counter = Counter()
    fp_type_class: Dict[str, Counter] = defaultdict(Counter)
    fn_type_class: Dict[str, Counter] = defaultdict(Counter)

    total_tp = total_fp = total_fn = 0
    total_gt = total_pred = 0

    for sample in view.iter_samples(progress=False):
        img_w = int(sample["image_width"] or 0)
        img_h = int(sample["image_height"] or 0)
        pred_objs = get_label_objects(sample[pred_field])
        gt_objs = get_label_objects(sample[gt_field])

        total_pred += len(pred_objs)
        total_gt += len(gt_objs)

        tp = fp = fn = 0
        fp_types: Counter = Counter()
        fn_types: Counter = Counter()
        scores: List[float] = []

        # ---------- 预测对象 ----------
        for obj in pred_objs:
            label = str(getattr(obj, "label", "unknown"))
            pred_class_counts[label] += 1
            status = getattr(obj, config.eval_key, None)
            if status is None:
                status = "fp"  # 理论上不会发生；防御性处理
            iou = getattr(obj, f"{config.eval_key}_iou", None)
            score = _confidence(obj)
            if score is not None:
                scores.append(score)

            error_type = ""
            if status == "tp":
                tp += 1
                tp_class[label] += 1
            else:
                fp += 1
                fp_class[label] += 1
                error_type = classify_fp(
                    obj, gt_objs, config.task, config, img_w, img_h
                )
                fp_types[error_type] += 1
                fp_type_global[error_type] += 1
                fp_type_class[label][error_type] += 1

            bb = object_bbox(obj)
            area = object_area_px(obj, img_w, img_h)
            per_object_rows.append(
                {
                    "split": config.split,
                    "image_id": str(sample.id),
                    "filepath": sample.filepath,
                    "object_type": "prediction",
                    "status": status,
                    "class_name": label,
                    "confidence": round(score, 6) if score is not None else "",
                    "x": round(bb[0] * img_w, 2) if bb else "",
                    "y": round(bb[1] * img_h, 2) if bb else "",
                    "w": round(bb[2] * img_w, 2) if bb else "",
                    "h": round(bb[3] * img_h, 2) if bb else "",
                    "area_px": round(area, 2),
                    "eval_iou": round(float(iou), 6) if iou is not None else "",
                    "error_type": error_type,
                    "detail": error_type if error_type else "",
                    "num_keypoints": _valid_keypoints(obj),
                }
            )

        # ---------- GT 对象 ----------
        for obj in gt_objs:
            label = str(getattr(obj, "label", "unknown"))
            gt_class_counts[label] += 1
            status = getattr(obj, config.eval_key, None)
            if status is None:
                status = "fn"
            iou = getattr(obj, f"{config.eval_key}_iou", None)

            error_type = ""
            if status == "fn":
                fn += 1
                fn_class[label] += 1
                error_type = classify_fn(obj, config, img_w, img_h)
                fn_types[error_type] += 1
                fn_type_global[error_type] += 1
                fn_type_class[label][error_type] += 1

            bb = object_bbox(obj)
            area = object_area_px(obj, img_w, img_h)
            per_object_rows.append(
                {
                    "split": config.split,
                    "image_id": str(sample.id),
                    "filepath": sample.filepath,
                    "object_type": "ground_truth",
                    "status": status,
                    "class_name": label,
                    "confidence": "",
                    "x": round(bb[0] * img_w, 2) if bb else "",
                    "y": round(bb[1] * img_h, 2) if bb else "",
                    "w": round(bb[2] * img_w, 2) if bb else "",
                    "h": round(bb[3] * img_h, 2) if bb else "",
                    "area_px": round(area, 2),
                    "eval_iou": round(float(iou), 6) if iou is not None else "",
                    "error_type": error_type,
                    "detail": error_type if error_type else "",
                    "num_keypoints": _valid_keypoints(obj),
                }
            )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_image_rows.append(
            {
                "split": config.split,
                "image_id": str(sample.id),
                "filepath": sample.filepath,
                "gt_count": len(gt_objs),
                "pred_count": len(pred_objs),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "fp_background": fp_types.get("background", 0),
                "fp_class_confusion": fp_types.get("class_confusion", 0),
                "fp_duplicate": fp_types.get("duplicate", 0),
                "fp_localization": fp_types.get("localization", 0),
                "fn_small_object": fn_types.get("small_object", 0),
                "fn_missed": fn_types.get("missed", 0),
                "score_min": round(min(scores), 6) if scores else "",
                "score_max": round(max(scores), 6) if scores else "",
            }
        )

    # ---------- 逐类汇总 ----------
    all_classes = sorted(
        set(gt_class_counts) | set(pred_class_counts) | set(tp_class)
        | set(fp_class) | set(fn_class)
    )
    per_class_rows: List[Dict[str, Any]] = []
    for label in all_classes:
        gt_n = int(gt_class_counts.get(label, 0))
        pred_n = int(pred_class_counts.get(label, 0))
        tp_n = int(tp_class.get(label, 0))
        fp_n = int(fp_class.get(label, 0))
        fn_n = int(fn_class.get(label, 0))
        precision = tp_n / (tp_n + fp_n) if tp_n + fp_n else 0.0
        recall = tp_n / (tp_n + fn_n) if tp_n + fn_n else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )
        per_class_rows.append(
            {
                "split": config.split,
                "class_name": label,
                "gt_count": gt_n,
                "pred_count": pred_n,
                "tp": tp_n,
                "fp": fp_n,
                "fn": fn_n,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "fp_background": fp_type_class[label].get("background", 0),
                "fp_class_confusion": fp_type_class[label].get("class_confusion", 0),
                "fp_duplicate": fp_type_class[label].get("duplicate", 0),
                "fp_localization": fp_type_class[label].get("localization", 0),
                "fn_small_object": fn_type_class[label].get("small_object", 0),
                "fn_missed": fn_type_class[label].get("missed", 0),
            }
        )

    # ---------- 写 CSV ----------
    write_csv(
        out_dir / f"per_detection_{config.task}_{config.split}.csv",
        per_object_rows,
        fieldnames=[
            "split", "image_id", "filepath", "object_type", "status",
            "class_name", "confidence", "x", "y", "w", "h", "area_px",
            "eval_iou", "error_type", "detail", "num_keypoints",
        ],
    )
    write_csv(
        out_dir / f"per_image_{config.task}_{config.split}.csv",
        per_image_rows,
        fieldnames=[
            "split", "image_id", "filepath", "gt_count", "pred_count",
            "tp", "fp", "fn", "precision", "recall",
            "fp_background", "fp_class_confusion", "fp_duplicate",
            "fp_localization", "fn_small_object", "fn_missed",
            "score_min", "score_max",
        ],
    )
    write_csv(
        out_dir / f"per_class_{config.task}_{config.split}.csv",
        per_class_rows,
        fieldnames=[
            "split", "class_name", "gt_count", "pred_count", "tp", "fp", "fn",
            "precision", "recall", "f1",
            "fp_background", "fp_class_confusion", "fp_duplicate",
            "fp_localization", "fn_small_object", "fn_missed",
        ],
    )

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    summary = {
        "task": config.task,
        "split": config.split,
        "num_images": len(view),
        "gt_count": total_gt,
        "pred_count": total_pred,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fp_types": dict(fp_type_global),
        "fn_types": dict(fn_type_global),
        "per_class": per_class_rows,
    }
    with open(
        out_dir / f"error_summary_{config.task}_{config.split}.json",
        "w", encoding="utf-8",
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 控制台摘要
    print("\n" + "=" * 70)
    print(f"FP/FN 误差分析 - {config.task} / {config.split}")
    print("=" * 70)
    print(f"图片数: {len(view)}  GT: {total_gt}  预测: {total_pred}")
    print(f"TP={total_tp}  FP={total_fp}  FN={total_fn}")
    print(f"Precision={precision:.4f}  Recall={recall:.4f}  F1={f1:.4f}")
    print(f"FP 类型: {dict(fp_type_global)}")
    print(f"FN 类型: {dict(fn_type_global)}")
    print("\n逐类指标:")
    for row in per_class_rows:
        print(
            f"  {row['class_name']:<14s} "
            f"GT={row['gt_count']:<5d} Pred={row['pred_count']:<5d} "
            f"TP={row['tp']:<5d} FP={row['fp']:<4d} FN={row['fn']:<4d} "
            f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f}"
        )
    print(f"\n输出目录: {out_dir}")

    return summary


# ---------------------------------------------------------------------------
# 3. 保存视图
# ---------------------------------------------------------------------------

def save_error_views(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
) -> Dict[str, fo.DatasetView]:
    """保存样本级/标签级 FP/FN 视图，便于在 App 中直接点击。"""
    _check_eval_fields(view, config.eval_key)
    eval_key = config.eval_key
    task = config.task
    split = config.split

    fp_view = view.match(F(f"{eval_key}_fp") > 0)
    fn_view = view.match(F(f"{eval_key}_fn") > 0)
    error_view = view.match(
        (F(f"{eval_key}_fp") > 0) | (F(f"{eval_key}_fn") > 0)
    )

    fp_only = fp_view.filter_labels(
        config.pred_field, F(eval_key) == "fp", only_matches=False
    )
    fn_only = fn_view.filter_labels(
        config.label_field, F(eval_key) == "fn", only_matches=False
    )
    errors_only = error_view.filter_labels(
        config.pred_field, F(eval_key) == "fp", only_matches=False
    ).filter_labels(
        config.label_field, F(eval_key) == "fn", only_matches=False
    )

    views: Dict[str, fo.DatasetView] = {
        f"{task}_fp_{split}": fp_view,
        f"{task}_fn_{split}": fn_view,
        f"{task}_errors_{split}": error_view,
        f"{task}_fp_only_{split}": fp_only,
        f"{task}_fn_only_{split}": fn_only,
        f"{task}_errors_only_{split}": errors_only,
    }

    for name, v in views.items():
        try:
            dataset.save_view(name, v, overwrite=True)
            logger.info("保存视图: %-32s (%d 个样本)", name, len(v))
        except Exception as exc:
            logger.warning("保存视图 %s 失败: %s", name, exc)

    # 控制台提示
    print("\n已保存视图:")
    for name, v in views.items():
        print(f"  {name:<32s} {len(v):>5d} 个样本")

    return views


# ---------------------------------------------------------------------------
# 4. App 启动 / 优雅关闭
# ---------------------------------------------------------------------------

def launch_app(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
) -> None:
    """启动 FiftyOne App，并阻塞到所有标签页关闭。

    - ``config.launch_app=False`` 时直接返回（对应 --no-launch）
    - 端口占用时自动重试一个随机端口
    - ``session.wait()`` 阻塞；Ctrl+C 也能优雅退出
    """
    if not config.launch_app:
        logger.info("--no-launch：不启动 FiftyOne App")
        return

    session = None
    try:
        logger.info("启动 FiftyOne App (port=%s) ...", config.app_port)
        session = fo.launch_app(
            dataset,
            view=view,
            port=config.app_port,
            auto=True,
        )
    except Exception as exc:
        logger.warning("指定端口启动失败，尝试自动端口: %s", exc)
        try:
            session = fo.launch_app(dataset, view=view, port=None, auto=True)
        except Exception as exc2:
            logger.error("FiftyOne App 启动失败: %s", exc2)
            return

    if session is None:
        logger.error("FiftyOne App 未启动")
        return

    print("\n" + "=" * 70)
    print("FiftyOne App 已启动")
    print("=" * 70)
    print("建议在左侧 Saved views 中依次查看：")
    print(f"  * {config.task}_fp_only_{config.split}   -> 只看 FP 预测")
    print(f"  * {config.task}_fn_only_{config.split}   -> 只看 FN GT")
    print(f"  * {config.task}_errors_only_{config.split} -> FP + FN 同时看")
    print("关闭所有 App 标签页或按 Ctrl+C 结束本进程。")

    try:
        session.wait()
    except KeyboardInterrupt:
        logger.info("收到 Ctrl+C，关闭 App 会话")
    finally:
        try:
            session.close()
        except Exception:
            pass
        logger.info("FiftyOne App 会话已关闭")


# ---------------------------------------------------------------------------
# 5. 顶层入口
# ---------------------------------------------------------------------------

def run_error_analysis(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
    launch: bool = True,
) -> Dict[str, Any]:
    """执行 FP/FN 统计 + 保存视图（可选启动 App）。"""
    logger.info("=" * 60)
    logger.info("开始 FP/FN 误差分析: task=%s, split=%s", config.task, config.split)
    logger.info("=" * 60)

    summary = compute_error_distribution(view, dataset, config)
    views = save_error_views(dataset, view, config)
    summary["views"] = {name: len(v) for name, v in views.items()}

    if launch:
        # 优先用“有错误的样本”启动 App；没有错误则用 split 全量
        error_view = views.get(f"{config.task}_errors_{config.split}", view)
        launch_app(dataset, error_view, config)

    return summary


# ---------------------------------------------------------------------------
# 6. CSV 小工具
# ---------------------------------------------------------------------------

def write_csv(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
