#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv8 ONNX 分割 / 姿态评估的公共工具
=====================================

本文件只被 ``pycocotools_test_seg.py`` 和 ``pycocotools_test_pose.py``
复用，不修改原来的 ``pycocotools_test.py``。

包含：
- letterbox 预处理
- 逐类别 NMS
- COCO category_id 映射（COCO 的 id 不是从 0 连续编号）
- mask / polygon / RLE 工具
- 贪心匹配与 FP/FN 细分
- COCOeval 指标打印
- per_image / per_class / per_detection CSV

依赖：numpy、opencv-python、pycocotools、onnxruntime
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ---------------------------------------------------------------------------
# 基础
# ---------------------------------------------------------------------------

def configure_stdio() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


@dataclass
class LetterboxMeta:
    r: float
    left: int
    top: int
    w0: int
    h0: int
    new_w: int
    new_h: int
    input_w: int
    input_h: int


def preprocess_image(
    image_path: str | Path,
    input_size: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, LetterboxMeta]:
    """YOLO letterbox：BGR->RGB、等比缩放、114 填充、/255、CHW。"""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    h0, w0 = img.shape[:2]
    if h0 <= 0 or w0 <= 0:
        raise ValueError(f"图片尺寸异常: {image_path} shape={img.shape}")

    in_h, in_w = int(input_size[0]), int(input_size[1])
    r = min(in_h / h0, in_w / w0)
    new_w = max(1, min(int(round(w0 * r)), in_w))
    new_h = max(1, min(int(round(h0 * r)), in_h))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw, dh = in_w - new_w, in_h - new_h
    left, right = dw // 2, dw - dw // 2
    top, bottom = dh // 2, dh - dh // 2
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )

    chw = padded[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.ascontiguousarray(chw, dtype=np.float32) / 255.0
    meta = LetterboxMeta(
        r=float(r), left=int(left), top=int(top), w0=int(w0), h0=int(h0),
        new_w=int(new_w), new_h=int(new_h), input_w=int(in_w), input_h=int(in_h),
    )
    return tensor, meta


def nms_per_class(
    boxes_xywh: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    conf_thres: float,
    iou_thres: float,
) -> np.ndarray:
    """逐类别 NMS；boxes_xywh 为像素 [x, y, w, h]。"""
    keep_parts: List[np.ndarray] = []
    for cls in np.unique(classes):
        idxs = np.where(classes == cls)[0]
        inds = cv2.dnn.NMSBoxes(
            bboxes=boxes_xywh[idxs].astype(np.float32).tolist(),
            scores=scores[idxs].astype(np.float32).tolist(),
            score_threshold=float(conf_thres),
            nms_threshold=float(iou_thres),
        )
        if isinstance(inds, tuple):  # 某些 OpenCV 版本
            inds = inds[0]
        inds = np.asarray(inds).flatten().astype(int)
        if inds.size:
            keep_parts.append(idxs[inds])
    if not keep_parts:
        return np.empty((0,), dtype=int)
    return np.concatenate(keep_parts)


def _as_chw(pred: np.ndarray) -> np.ndarray:
    """把 [1, C, N] 或 [1, N, C] 统一为 [C, N]。"""
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        raise ValueError(f"模型输出维度异常: {pred.shape}")
    if pred.shape[0] > pred.shape[1]:
        pred = pred.T
    return pred


def resolve_category_ids(
    coco_gt: COCO,
    num_classes: int,
    explicit: Optional[Sequence[int]] = None,
) -> List[int]:
    """YOLO class index -> COCO category_id。

    COCO 的 category_id 常见为 1..90（中间有空洞），并不是 0..79。
    默认按 GT ``categories`` 的 id 升序映射；如果模型类别数不匹配，
    必须显式传 ``--category-ids``。
    """
    gt_ids = sorted(int(c["id"]) for c in coco_gt.dataset.get("categories", []))
    if explicit is not None:
        ids = [int(v) for v in explicit]
        if len(ids) != num_classes:
            raise ValueError(
                f"--category-ids 数量={len(ids)} 与模型类别数={num_classes} 不一致"
            )
        return ids
    if len(gt_ids) != num_classes:
        raise ValueError(
            f"模型类别数={num_classes}，但 GT categories 数量={len(gt_ids)}。"
            "请用 --category-ids 显式指定 class_index -> category_id 的映射。"
        )
    return gt_ids


def category_names(coco_gt: COCO) -> Dict[int, str]:
    return {
        int(c["id"]): str(c.get("name", c["id"]))
        for c in coco_gt.dataset.get("categories", [])
    }


def tag(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


# ---------------------------------------------------------------------------
# mask / polygon / RLE
# ---------------------------------------------------------------------------

def mask_to_polygons(
    mask: np.ndarray,
    min_area: float = 4.0,
    epsilon_ratio: float = 0.001,
) -> List[List[float]]:
    """二值 mask -> COCO polygon 列表（只保留外轮廓，忽略洞）。"""
    mask_u8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: List[List[float]] = []
    h, w = mask_u8.shape[:2]
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        peri = float(cv2.arcLength(contour, True))
        eps = max(0.5, epsilon_ratio * peri)
        approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        pts: List[float] = []
        for x, y in approx:
            x = float(min(max(float(x), 0.0), max(w - 1, 0)))
            y = float(min(max(float(y), 0.0), max(h - 1, 0)))
            pts.extend([round(x, 2), round(y, 2)])
        if len(pts) >= 6:
            polygons.append(pts)
    return polygons


def ann_to_rle(ann: Dict[str, Any], height: int, width: int):
    """COCO annotation（polygon 或 RLE）-> 单个 RLE。"""
    seg = ann.get("segmentation")
    if seg is None:
        raise ValueError("annotation 没有 segmentation")
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, height, width)
        return mask_utils.merge(rles)
    if isinstance(seg, dict):
        if isinstance(seg.get("counts"), list):
            rles = mask_utils.frPyObjects(seg, height, width)
            return mask_utils.merge(rles)
        return seg
    raise ValueError(f"不支持的 segmentation 类型: {type(seg)!r}")


def polygons_to_rle(polygons: Sequence[Sequence[float]], height: int, width: int):
    rles = mask_utils.frPyObjects(list(polygons), height, width)
    return mask_utils.merge(rles)


def rle_iou(a, b, crowd: int = 0) -> float:
    """两个 RLE 的 mask IoU；crowd=1 时使用 COCO crowd IoU。"""
    if a is None or b is None:
        return 0.0
    iou = mask_utils.iou([a], [b], [int(crowd)])
    return float(iou[0, 0]) if iou.size else 0.0


def rle_area(rle) -> float:
    return float(mask_utils.area(rle))


# ---------------------------------------------------------------------------
# OKS（姿态）
# ---------------------------------------------------------------------------

COCO17_SIGMAS = np.array([
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079,
    0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087,
    0.087, 0.089, 0.089,
], dtype=np.float64)


def parse_sigmas(value: str, num_keypoints: int) -> np.ndarray:
    """``coco17`` 或逗号分隔的 sigma 列表。"""
    if value is None or value == "" or value.lower() == "coco17":
        if num_keypoints != 17:
            raise ValueError(
                f"默认 coco17 有 17 个 sigma，但模型关键点数={num_keypoints}；"
                "请用 --sigmas 显式提供。"
            )
        return COCO17_SIGMAS.copy()
    sigmas = np.array([float(x.strip()) for x in value.split(",")], dtype=np.float64)
    if sigmas.size != num_keypoints:
        raise ValueError(
            f"sigma 数量={sigmas.size} 与关键点数={num_keypoints} 不一致"
        )
    return sigmas


def oks(
    pred_kpts: Sequence[float],
    gt_kpts: Sequence[float],
    gt_area: float,
    sigmas: np.ndarray,
) -> float:
    """COCO OKS，pred/gt 均为 [x1,y1,v1,...]。

    与 pycocotools ``COCOeval.computeOks`` 保持一致：
    ``e = (dx^2 + dy^2) / (2*sigma)^2 / (gt_area + eps) / 2``，
    只对 GT 中 ``v > 0`` 的点求平均；若没有可见点则返回 0。
    """
    if gt_area is None or gt_area <= 0:
        return 0.0
    p = np.asarray(pred_kpts, dtype=np.float64).reshape(-1, 3)
    g = np.asarray(gt_kpts, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] != g.shape[0] or p.shape[0] != len(sigmas):
        return 0.0
    visible = g[:, 2] > 0
    if not np.any(visible):
        return 0.0
    dx = g[visible, 0] - p[visible, 0]
    dy = g[visible, 1] - p[visible, 1]
    vars_ = (sigmas[visible] * 2.0) ** 2
    e = (dx ** 2 + dy ** 2) / vars_ / (float(gt_area) + np.spacing(1)) / 2.0
    return float(np.mean(np.exp(-e)))


# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------

def parse_input_size(value: str) -> Tuple[int, int]:
    """``640`` 或 ``640x640`` -> (h, w)。"""
    text = str(value).lower().replace(" ", "")
    if "x" in text:
        w, h = text.split("x", 1)
        return int(h), int(w)
    return int(text), int(text)


def create_session(model_path: str | Path, device: str = "cpu"):
    """创建 onnxruntime session；device=cuda 时优先 CUDA，失败自动回退 CPU。"""
    import onnxruntime as ort

    if device not in ("cpu", "cuda"):
        raise ValueError("device 只能是 cpu 或 cuda")
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device == "cuda"
        else ["CPUExecutionProvider"]
    )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=providers
    )
    active = sess.get_providers()
    print(f"[ORT] model={model_path}")
    print(f"[ORT] providers={active}")
    return sess


def build_image_index(images_dir: str | Path) -> Dict[str, Path]:
    """basename -> 路径，用于兼容 COCO file_name 带子目录的情况。"""
    root = Path(images_dir)
    index: Dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
        }:
            index.setdefault(p.name, p)
    return index


def find_image(
    images_dir: str | Path,
    file_name: str,
    image_index: Optional[Dict[str, Path]] = None,
) -> Optional[Path]:
    root = Path(images_dir)
    direct = root / file_name
    if direct.is_file():
        return direct
    by_name = root / Path(file_name).name
    if by_name.is_file():
        return by_name
    if image_index is None:
        image_index = build_image_index(root)
    return image_index.get(Path(file_name).name)


# ---------------------------------------------------------------------------
# 贪心匹配
# ---------------------------------------------------------------------------

def match_objects(
    preds: Sequence[Dict[str, Any]],
    gts: Sequence[Dict[str, Any]],
    iou_fn: Callable[[Dict[str, Any], Dict[str, Any]], float],
    iou_thr: float,
    loc_iou: float,
    small_area_px: float,
) -> Dict[str, Any]:
    """通用贪心匹配。

    preds 元素至少含：label, score, area
    gts   元素至少含：label, area
    返回 pred_results / gt_results / tp / fp / fn。
    """
    gt_state = []
    for i, g in enumerate(gts):
        gt_state.append({
            "idx": i,
            "label": g["label"],
            "area": float(g.get("area", 0.0)),
            "matched": False,
            "match_iou": 0.0,
        })

    pred_state = []
    for i, p in enumerate(preds):
        pred_state.append({
            "idx": i,
            "label": p["label"],
            "score": float(p.get("score", 0.0)),
            "area": float(p.get("area", 0.0)),
            "status": "fp",
            "fp_type": "background",
            "match_iou": 0.0,
        })

    gt_results = [
        {"status": "fn", "match_iou": 0.0, "fn_cause": "missed"}
        for _ in gt_state
    ]

    for p, ps in zip(preds, pred_state):
        best = None
        best_iou = 0.0
        for g, gs in zip(gts, gt_state):
            if gs["matched"] or gs["label"] != ps["label"]:
                continue
            value = float(iou_fn(p, g))
            if value > best_iou:
                best_iou, best = value, gs

        if best is not None and best_iou >= iou_thr:
            best["matched"] = True
            best["match_iou"] = best_iou
            gt_results[best["idx"]] = {
                "status": "tp", "match_iou": best_iou, "fn_cause": None,
            }
            ps["status"] = "tp"
            ps["fp_type"] = None
            ps["match_iou"] = best_iou
            continue

        same_dup = 0.0
        diff_cls = 0.0
        any_overlap = 0.0
        for g, gs in zip(gts, gt_state):
            value = float(iou_fn(p, g))
            if gs["label"] == ps["label"]:
                if gs["matched"]:
                    same_dup = max(same_dup, value)
            else:
                diff_cls = max(diff_cls, value)
            any_overlap = max(any_overlap, value)

        if same_dup >= iou_thr:
            ps["fp_type"] = "duplicate"
        elif diff_cls >= iou_thr:
            ps["fp_type"] = "class_confusion"
        elif any_overlap >= loc_iou:
            ps["fp_type"] = "localization"
        else:
            ps["fp_type"] = "background"
        ps["match_iou"] = max(best_iou, same_dup, diff_cls, any_overlap)

    for gs, r in zip(gt_state, gt_results):
        if r["status"] == "tp":
            continue
        r["fn_cause"] = (
            "small_object" if gs["area"] < small_area_px else "missed"
        )

    tp = sum(1 for p in pred_state if p["status"] == "tp")
    fp = sum(1 for p in pred_state if p["status"] == "fp")
    fn = sum(1 for r in gt_results if r["status"] == "fn")
    return {
        "pred_results": pred_state,
        "gt_results": gt_results,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_count": len(gts),
        "pred_count": len(preds),
    }


def build_match_records(
    match: Dict[str, Any],
    preds: Sequence[Dict[str, Any]],
    gts: Sequence[Dict[str, Any]],
    image: str,
    image_id: int,
) -> Dict[str, Any]:
    """把一次匹配整理成 CSV / 汇总需要的记录。"""
    return {
        "image": image,
        "image_id": image_id,
        "gt_count": match["gt_count"],
        "pred_count": match["pred_count"],
        "tp": match["tp"],
        "fp": match["fp"],
        "fn": match["fn"],
        "preds": list(preds),
        "gts": list(gts),
        "pred_results": match["pred_results"],
        "gt_results": match["gt_results"],
    }


def summarize_match(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    fp_types: Counter = Counter()
    fn_causes: Counter = Counter()
    per_class: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "gt_count": 0, "pred_count": 0, "tp": 0, "fp": 0, "fn": 0,
        "fp_background": 0, "fp_class_confusion": 0,
        "fp_duplicate": 0, "fp_localization": 0,
        "fn_small_object": 0, "fn_missed": 0,
    })
    for rec in records:
        for p, r in zip(rec["preds"], rec["pred_results"]):
            acc = per_class[p["label"]]
            acc["pred_count"] += 1
            if r["status"] == "tp":
                acc["tp"] += 1
            else:
                acc["fp"] += 1
                acc[f"fp_{r['fp_type']}"] += 1
                fp_types[r["fp_type"]] += 1
        for g, r in zip(rec["gts"], rec["gt_results"]):
            acc = per_class[g["label"]]
            acc["gt_count"] += 1
            if r["status"] == "tp":
                continue
            acc["fn"] += 1
            acc[f"fn_{r['fn_cause']}"] += 1
            fn_causes[r["fn_cause"]] += 1

    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "fp_types": dict(fp_types),
        "fn_causes": dict(fn_causes),
        "per_class": dict(per_class),
    }


# ---------------------------------------------------------------------------
# COCOeval / 打印
# ---------------------------------------------------------------------------

_BBOX_NAMES = [
    "AP@[.5:.95]", "AP@.50", "AP@.75",
    "AP small", "AP medium", "AP large",
    "AR@1", "AR@10", "AR@100",
    "AR small", "AR medium", "AR large",
]

_KEYPOINT_NAMES = [
    "AP@[.5:.95]", "AP@.50", "AP@.75",
    "AP medium", "AP large",
    "AR@[.5:.95]", "AR@.50", "AR@.75",
    "AR medium", "AR large",
]


def _fmt_metric(value: float) -> str:
    if value is None or not math.isfinite(float(value)) or float(value) < 0:
        return "   -   "
    return f"{float(value):.4f}"


def run_coco_eval(
    coco_gt: COCO,
    results: Sequence[Dict[str, Any]],
    iou_type: str,
    img_ids: Optional[Sequence[int]] = None,
    kpt_sigmas: Optional[Sequence[float]] = None,
) -> COCOeval:
    coco_dt = coco_gt.loadRes(list(results))
    ev = COCOeval(coco_gt, coco_dt, iouType=iou_type)
    if img_ids is not None:
        ev.params.imgIds = [int(i) for i in img_ids]
    if iou_type == "keypoints" and kpt_sigmas is not None:
        ev.params.kpt_oks_sigmas = np.asarray(kpt_sigmas, dtype=np.float64)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev


def print_coco_stats(ev: COCOeval, title: str) -> None:
    names = _KEYPOINT_NAMES if ev.params.iouType == "keypoints" else _BBOX_NAMES
    print(f"\n--- {title} ---")
    for name, value in zip(names, ev.stats):
        print(f"  {name:14s}: {_fmt_metric(float(value))}")


def print_threshold_metrics(
    summary: Dict[str, Any],
    cat_names: Dict[int, str],
    conf: float,
    threshold_name: str,
    threshold: float,
) -> None:
    print(
        f"\n--- 固定阈值指标 (conf>={conf:g}, {threshold_name}>={threshold:g}) ---"
    )
    print(
        f"  {'class':14s}{'GT':>6}{'Pred':>6}{'TP':>6}{'FP':>6}{'FN':>6}"
        f"{'P':>8}{'R':>8}{'F1':>8}"
    )
    for cid in sorted(summary["per_class"]):
        c = summary["per_class"][cid]
        print(
            f"  {cat_names.get(cid, str(cid)):14s}"
            f"{c['gt_count']:>6}{c['pred_count']:>6}{c['tp']:>6}"
            f"{c['fp']:>6}{c['fn']:>6}"
            f"{safe_div(c['tp'], c['tp'] + c['fp']):>8.3f}"
            f"{safe_div(c['tp'], c['tp'] + c['fn']):>8.3f}"
            f"{safe_div(2 * c['tp'], 2 * c['tp'] + c['fp'] + c['fn']):>8.3f}"
        )
    print(
        f"  {'ALL':14s}{'-':>6}{'-':>6}{summary['tp']:>6}"
        f"{summary['fp']:>6}{summary['fn']:>6}"
        f"{summary['precision']:>8.3f}{summary['recall']:>8.3f}"
        f"{summary['f1']:>8.3f}"
    )
    print(f"  FP 类型: {summary['fp_types']}")
    print(f"  FN 类型: {summary['fn_causes']}")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_match_csvs(
    records: Sequence[Dict[str, Any]],
    out_dir: Path,
    prefix: str,
    split: str,
    config_tag: str,
    cat_names: Optional[Dict[int, str]] = None,
) -> Dict[str, Path]:
    """输出 per_image / per_class / per_detection 三张 CSV。"""
    per_image: List[Dict[str, Any]] = []
    per_detection: List[Dict[str, Any]] = []
    summary = summarize_match(records)
    cat_meta = {int(k): str(v) for k, v in (cat_names or {}).items()}

    for rec in records:
        fp_types = Counter(
            r["fp_type"] for r in rec["pred_results"] if r["status"] == "fp"
        )
        fn_causes = Counter(
            r["fn_cause"] for r in rec["gt_results"] if r["status"] == "fn"
        )
        scores = [float(p["score"]) for p in rec["preds"]]
        per_image.append({
            "split": split,
            "image_id": rec["image_id"],
            "image": rec["image"],
            "gt_count": rec["gt_count"],
            "pred_count": rec["pred_count"],
            "tp": rec["tp"],
            "fp": rec["fp"],
            "fn": rec["fn"],
            "precision": round(safe_div(rec["tp"], rec["tp"] + rec["fp"]), 6),
            "recall": round(safe_div(rec["tp"], rec["tp"] + rec["fn"]), 6),
            "fp_background": fp_types.get("background", 0),
            "fp_class_confusion": fp_types.get("class_confusion", 0),
            "fp_duplicate": fp_types.get("duplicate", 0),
            "fp_localization": fp_types.get("localization", 0),
            "fn_small_object": fn_causes.get("small_object", 0),
            "fn_missed": fn_causes.get("missed", 0),
            "score_min": round(min(scores), 6) if scores else "",
            "score_max": round(max(scores), 6) if scores else "",
        })

        for p, r in zip(rec["preds"], rec["pred_results"]):
            per_detection.append({
                "split": split,
                "image_id": rec["image_id"],
                "image": rec["image"],
                "status": "TP" if r["status"] == "tp" else "FP",
                "class_id": p["label"],
                "class_name": p.get("name", str(p["label"])),
                "score": round(float(p["score"]), 6),
                "x": round(float(p.get("x", 0.0)), 2),
                "y": round(float(p.get("y", 0.0)), 2),
                "w": round(float(p.get("w", 0.0)), 2),
                "h": round(float(p.get("h", 0.0)), 2),
                "area_px": round(float(p.get("area", 0.0)), 2),
                "match_iou": round(float(r["match_iou"]), 6),
                "detail": r["fp_type"] or "",
            })

        for g, r in zip(rec["gts"], rec["gt_results"]):
            if r["status"] != "fn":
                continue
            per_detection.append({
                "split": split,
                "image_id": rec["image_id"],
                "image": rec["image"],
                "status": "FN",
                "class_id": g["label"],
                "class_name": g.get("name", str(g["label"])),
                "score": "",
                "x": round(float(g.get("x", 0.0)), 2),
                "y": round(float(g.get("y", 0.0)), 2),
                "w": round(float(g.get("w", 0.0)), 2),
                "h": round(float(g.get("h", 0.0)), 2),
                "area_px": round(float(g.get("area", 0.0)), 2),
                "match_iou": round(float(r["match_iou"]), 6),
                "detail": r["fn_cause"] or "",
            })

    per_class = []
    for cid, c in sorted(summary["per_class"].items()):
        per_class.append({
            "split": split,
            "class_id": cid,
            "class_name": cat_meta.get(cid, str(cid)),
            "gt_count": c["gt_count"],
            "pred_count": c["pred_count"],
            "tp": c["tp"],
            "fp": c["fp"],
            "fn": c["fn"],
            "precision": round(safe_div(c["tp"], c["tp"] + c["fp"]), 6),
            "recall": round(safe_div(c["tp"], c["tp"] + c["fn"]), 6),
            "f1": round(safe_div(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]), 6),
            "fp_background": c["fp_background"],
            "fp_class_confusion": c["fp_class_confusion"],
            "fp_duplicate": c["fp_duplicate"],
            "fp_localization": c["fp_localization"],
            "fn_small_object": c["fn_small_object"],
            "fn_missed": c["fn_missed"],
        })

    p_image = out_dir / f"per_image_{prefix}_{config_tag}.csv"
    p_class = out_dir / f"per_class_{prefix}_{config_tag}.csv"
    p_det = out_dir / f"per_detection_{prefix}_{config_tag}.csv"
    write_csv(p_image, per_image, [
        "split", "image_id", "image", "gt_count", "pred_count",
        "tp", "fp", "fn", "precision", "recall",
        "fp_background", "fp_class_confusion", "fp_duplicate", "fp_localization",
        "fn_small_object", "fn_missed", "score_min", "score_max",
    ])
    write_csv(p_class, per_class, [
        "split", "class_id", "class_name", "gt_count", "pred_count",
        "tp", "fp", "fn", "precision", "recall", "f1",
        "fp_background", "fp_class_confusion", "fp_duplicate", "fp_localization",
        "fn_small_object", "fn_missed",
    ])
    write_csv(p_det, per_detection, [
        "split", "image_id", "image", "status", "class_id", "class_name",
        "score", "x", "y", "w", "h", "area_px", "match_iou", "detail",
    ])
    return {"per_image": p_image, "per_class": p_class, "per_detection": p_det}


# ---------------------------------------------------------------------------
# JSON 输出
# ---------------------------------------------------------------------------

def write_coco_json(
    output_path: Path,
    coco_gt: COCO,
    annotations: Sequence[Dict[str, Any]],
    output_format: str,
    info: Dict[str, Any],
    image_ids: Optional[Sequence[int]] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "result":
        data: Any = [
            {
                "image_id": int(a["image_id"]),
                "category_id": int(a["category_id"]),
                "bbox": a.get("bbox"),
                "score": float(a["score"]),
                **({"segmentation": a["segmentation"]} if "segmentation" in a else {}),
                **({"keypoints": a["keypoints"]} if "keypoints" in a else {}),
                **({"num_keypoints": a["num_keypoints"]} if "num_keypoints" in a else {}),
            }
            for a in annotations
        ]
    else:
        images = coco_gt.dataset.get("images", [])
        if image_ids is not None:
            wanted = {int(i) for i in image_ids}
            images = [img for img in images if int(img["id"]) in wanted]
        data = {
            "info": info,
            "images": images,
            "categories": coco_gt.dataset.get("categories", []),
            "annotations": list(annotations),
        }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
