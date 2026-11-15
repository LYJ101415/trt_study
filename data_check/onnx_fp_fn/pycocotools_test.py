#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv8 ONNX 推理 + COCO 指标 + 生成 check_dataset.py 可用的预测 JSON
====================================================================

修复内容
--------
1. NMS 输入格式错误：cv2.dnn.NMSBoxes 需要 [x, y, w, h]，原代码传的是 xyxy。
2. NMS 未按类别分开：原代码会把不同类别的重叠框互相抑制；现改为逐类别 NMS。
3. 坐标还原错误：原代码用 dw/2、dh/2 近似左/上 padding，padding 为奇数时偏移；
   现由预处理返回真实的 left/top。
4. 越界裁剪不完整：现同时裁剪 x2/y2 到原图宽高，并过滤零面积框。
5. max_det 在 NMS 之前截断，可能丢框；现先做 NMS，再按分数取 max_det。
6. 输出 JSON 改为完整 COCO 字典（images/categories/annotations），可直接用于：
      python check_dataset.py --coco-json detections.json --pred-split val --eval
   也兼容原来的 COCO result 裸列表：--format result。
7. 终端输出：
   - COCO 12 项指标（AP/AP50/AP75/APs/APm/APl/AR...）
   - 逐类 AP / AP50 / AP75
   - 指定 conf/IoU 下的逐类 TP/FP/FN/P/R/F1

用法
----
    conda activate fiftyone_env
    cd D:\\CV_FILE\\my_FILE\\CV_yolov8\\fiftyone_file

    # 默认：conf=0.001（算 mAP），IoU=0.65，输出完整 COCO
    python filter/pycocotools_test.py

    # 快速验证前 20 张
    python filter/pycocotools_test.py --limit 20

    # 指定输出、阈值
    python filter/pycocotools_test.py \
        --onnx D:/CV_FILE/models/yolov8s.onnx \
        --images D:/CV_FILE/my_FILE/CV_yolov8/datasets/Data_DeepPCB_YOLO/images/val \
        --ann D:/CV_FILE/my_FILE/CV_yolov8/datasets/Data_DeepPCB_YOLO/images/val_coco.json \
        --output D:/CV_FILE/detections_fixed.json \
        --conf 0.001 --iou 0.65 --eval-conf 0.25 --eval-iou 0.5

    # 只输出裸 COCO result 列表（旧格式）
    python filter/pycocotools_test.py --format result
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ============================================================================
# 预处理 / 后处理
# ============================================================================

def preprocess_image(
    image_path,
    input_size: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, Tuple[float, int, int, int, int]]:
    """
    Letterbox 预处理：BGR -> RGB，等比缩放后补边到 input_size，归一化到 [0,1]。

    Returns:
        img_tensor: float32, [3, H, W], RGB, [0,1]
        meta: (r, left, top, w0, h0)
              r     缩放比例
              left  左侧真实 padding
              top   上方真实 padding
              w0    原图宽
              h0    原图高
    """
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

    # HWC -> CHW, BGR -> RGB, /255
    padded = padded[:, :, ::-1].transpose(2, 0, 1)
    img_tensor = np.ascontiguousarray(padded, dtype=np.float32) / 255.0
    return img_tensor, (float(r), int(left), int(top), int(w0), int(h0))


def _nms_per_class(
    boxes_xywh: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    conf_thres: float,
    iou_thres: float,
) -> np.ndarray:
    """逐类别 NMS。boxes_xywh 必须是 [x, y, w, h]。"""
    keep_parts: List[np.ndarray] = []
    for cls in np.unique(classes):
        idxs = np.where(classes == cls)[0]
        inds = cv2.dnn.NMSBoxes(
            bboxes=boxes_xywh[idxs].astype(np.float32).tolist(),
            scores=scores[idxs].astype(np.float32).tolist(),
            score_threshold=float(conf_thres),
            nms_threshold=float(iou_thres),
        )
        if isinstance(inds, tuple):  # 某些 OpenCV 版本返回 (indices, scores)
            inds = inds[0]
        inds = np.asarray(inds).flatten().astype(int)
        if inds.size:
            keep_parts.append(idxs[inds])

    if not keep_parts:
        return np.empty((0,), dtype=int)
    return np.concatenate(keep_parts)


def postprocess_yolo(
    pred: np.ndarray,
    meta: Tuple[float, int, int, int, int],
    conf_thres: float = 0.001,
    iou_thres: float = 0.65,
    max_det: int = 300,
    max_nms: int = 30000,
    num_classes: Optional[int] = None,
) -> List[List[float]]:
    """
    YOLOv8 输出后处理。

    pred: [1, 4+nc, N] 或 [1, N, 4+nc]（YOLOv8 无 objectness）
    num_classes: 数据集类别数；提供时按 4+nc 精确判断输出布局。
    返回: [[x1, y1, x2, y2, score, class_id], ...]，坐标为原图像素。
    """
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        raise ValueError(f"不支持的模型输出维度: {pred.shape}")

    if num_classes is not None:
        expected = 4 + int(num_classes)
        if pred.shape[0] == expected:
            pred = pred.T          # [4+nc, N] -> [N, 4+nc]
        elif pred.shape[1] != expected:
            raise ValueError(
                f"模型输出形状 {pred.shape} 与类别数 {num_classes} 不匹配"
                f"（期望某一维为 {expected}）"
            )
    elif pred.shape[0] < pred.shape[1]:
        pred = pred.T              # 兜底：按列数大于行数判断
    if pred.shape[1] < 6:
        raise ValueError(f"模型输出列数异常: {pred.shape}，应为 4+类别数")

    boxes_xywh = pred[:, :4].astype(np.float32)
    cls_scores = pred[:, 4:].astype(np.float32)
    max_scores = cls_scores.max(axis=1)
    max_classes = cls_scores.argmax(axis=1).astype(np.int64)

    # 过滤低分 / NaN
    mask = np.isfinite(max_scores) & (max_scores > float(conf_thres))
    if not mask.any():
        return []
    boxes_xywh = boxes_xywh[mask]
    max_scores = max_scores[mask]
    max_classes = max_classes[mask]

    # 先保留足够多的候选，NMS 后再截断 max_det
    if len(max_scores) > max_nms:
        topk = np.argsort(-max_scores)[:max_nms]
        boxes_xywh = boxes_xywh[topk]
        max_scores = max_scores[topk]
        max_classes = max_classes[topk]

    # xywh -> xyxy（letterbox 坐标）
    x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # 去 padding + 还原缩放（使用真实 left/top）
    r, left, top, w0, h0 = meta
    if r <= 0:
        return []
    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - left) / r
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - top) / r

    # 裁剪到原图范围
    boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0.0, float(w0))
    boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0.0, float(h0))

    # 过滤零面积框
    wh = boxes_xyxy[:, [2, 3]] - boxes_xyxy[:, [0, 1]]
    valid = (wh[:, 0] > 1e-6) & (wh[:, 1] > 1e-6)
    boxes_xyxy = boxes_xyxy[valid]
    max_scores = max_scores[valid]
    max_classes = max_classes[valid]
    if len(max_scores) == 0:
        return []

    # 【修复点】NMS 使用 xywh，并逐类别执行
    boxes_xywh_orig = np.stack(
        [
            boxes_xyxy[:, 0],
            boxes_xyxy[:, 1],
            boxes_xyxy[:, 2] - boxes_xyxy[:, 0],
            boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
        ],
        axis=1,
    )
    keep = _nms_per_class(
        boxes_xywh_orig, max_scores, max_classes, conf_thres, iou_thres
    )
    if keep.size == 0:
        return []

    # 按分数排序后截断 max_det
    keep = keep[np.argsort(-max_scores[keep])][: int(max_det)]

    detections: List[List[float]] = []
    for i in keep:
        bx1, by1, bx2, by2 = boxes_xyxy[i]
        detections.append([
            float(bx1), float(by1), float(bx2), float(by2),
            float(max_scores[i]), int(max_classes[i]),
        ])
    return detections


# ============================================================================
# JSON 输出
# ============================================================================

def build_coco_annotations(results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把内部结果整理成带 id/area/iscrowd 的 COCO annotation 列表。"""
    anns: List[Dict[str, Any]] = []
    for r in results:
        try:
            x, y, w, h = (float(v) for v in r["bbox"])
            image_id = int(r["image_id"])
            category_id = int(r["category_id"])
            score = float(r["score"])
        except Exception:
            continue
        if w <= 0 or h <= 0:
            continue
        anns.append({
            "id": len(anns) + 1,
            "image_id": image_id,
            "category_id": category_id,
            "bbox": [round(x, 4), round(y, 4), round(w, 4), round(h, 4)],
            "area": round(w * h, 4),
            "iscrowd": 0,
            "score": round(score, 6),
        })
    return anns


def write_predictions_json(
    output_path: Path,
    coco_gt: COCO,
    annotations: Sequence[Dict[str, Any]],
    output_format: str,
    model_path: str,
    conf_thres: float,
    iou_thres: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "result":
        data: Any = [
            {
                "image_id": a["image_id"],
                "category_id": a["category_id"],
                "bbox": a["bbox"],
                "score": a["score"],
            }
            for a in annotations
        ]
    else:
        data = {
            "info": {
                "description": "YOLOv8 ONNX predictions for check_dataset.py",
                "source_model": str(Path(model_path).resolve()),
                "conf_thres": conf_thres,
                "iou_thres": iou_thres,
                "num_images": len(coco_gt.dataset.get("images", [])),
                "num_categories": len(coco_gt.dataset.get("categories", [])),
                "num_annotations": len(annotations),
            },
            "images": coco_gt.dataset.get("images", []),
            "categories": coco_gt.dataset.get("categories", []),
            "annotations": list(annotations),
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================================
# 指标
# ============================================================================

def _fmt_metric(v: float) -> str:
    if v is None or (isinstance(v, (int, float)) and (v < 0 or v != v)):
        return "   -   "
    return f"{v:.4f}"


def iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def print_coco_metrics(
    coco_eval: COCOeval,
    coco_gt: COCO,
    img_ids: Optional[Sequence[int]] = None,
) -> None:
    stats = coco_eval.stats
    names = [
        "AP@[.5:.95]", "AP@.50", "AP@.75",
        "AP small", "AP medium", "AP large",
        "AR@1", "AR@10", "AR@100",
        "AR small", "AR medium", "AR large",
    ]
    print("\n--- COCO bbox 指标 ---")
    for name, value in zip(names, stats):
        print(f"  {name:14s}: {_fmt_metric(float(value))}")

    eval_data = getattr(coco_eval, "eval", None)
    precision = eval_data.get("precision") if eval_data else None
    if precision is None or precision.size == 0:
        return

    print("\n--- 逐类 AP ---")
    print(f"  {'class':12s}{'GT':>6}{'AP@.5:.95':>12}{'AP@.50':>9}{'AP@.75':>9}")
    cat_ids = list(coco_eval.params.catIds)
    t75 = min(5, precision.shape[0] - 1)
    for k, cid in enumerate(cat_ids):
        name = str(coco_gt.cats.get(int(cid), {}).get("name", cid))
        if img_ids is None:
            gt_n = len(coco_gt.getAnnIds(catIds=[int(cid)]))
        else:
            gt_n = len(coco_gt.getAnnIds(
                imgIds=[int(i) for i in img_ids], catIds=[int(cid)]
            ))

        p = precision[:, :, k, 0, 2]
        p = p[p > -1]
        ap = float(p.mean()) if p.size else float("nan")

        p50 = precision[0, :, k, 0, 2]
        p50 = p50[p50 > -1]
        ap50 = float(p50.mean()) if p50.size else float("nan")

        p75 = precision[t75, :, k, 0, 2]
        p75 = p75[p75 > -1]
        ap75 = float(p75.mean()) if p75.size else float("nan")

        print(
            f"  {name:12s}{gt_n:>6}{_fmt_metric(ap):>12}"
            f"{_fmt_metric(ap50):>9}{_fmt_metric(ap75):>9}"
        )


def evaluate_at_threshold(
    coco_gt: COCO,
    results: Sequence[Dict[str, Any]],
    conf_thres: float,
    iou_thres: float,
    img_ids: Optional[Sequence[int]] = None,
) -> Dict[int, Dict[str, int]]:
    """
    在固定 conf/IoU 下做逐图贪心匹配，返回每类 TP/FP/FN/GT/Pred。
    预测与 GT 均使用 COCO 绝对像素 xywh。
    """
    per_cls: Dict[int, Dict[str, int]] = defaultdict(
        lambda: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0}
    )
    if img_ids is None:
        img_ids = coco_gt.getImgIds()

    pred_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for p in results:
        try:
            if float(p.get("score", 0.0)) >= conf_thres:
                pred_by_img[int(p["image_id"])].append(p)
        except Exception:
            continue

    for iid in img_ids:
        gt_anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[int(iid)]))
        gts = [(int(a["category_id"]), a["bbox"]) for a in gt_anns]
        preds = sorted(
            pred_by_img.get(int(iid), []),
            key=lambda z: -float(z.get("score", 0.0)),
        )

        for cid, _ in gts:
            per_cls[cid]["gt"] += 1
        for p in preds:
            per_cls[int(p["category_id"])]["pred"] += 1

        matched = [False] * len(gts)
        for p in preds:
            pcid = int(p["category_id"])
            pbox = p["bbox"]
            best_j = -1
            best_iou = 0.0
            for j, (gcid, gbox) in enumerate(gts):
                if matched[j] or gcid != pcid:
                    continue
                v = iou_xywh(pbox, gbox)
                if v > best_iou:
                    best_iou, best_j = v, j

            if best_j >= 0 and best_iou >= iou_thres:
                matched[best_j] = True
                per_cls[pcid]["tp"] += 1
            else:
                per_cls[pcid]["fp"] += 1

        for j, is_matched in enumerate(matched):
            if not is_matched:
                per_cls[gts[j][0]]["fn"] += 1

    return per_cls


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def print_threshold_metrics(
    coco_gt: COCO,
    per_cls: Dict[int, Dict[str, int]],
    conf_thres: float,
    iou_thres: float,
) -> None:
    print(f"\n--- 固定阈值指标 (conf>={conf_thres:g}, IoU>={iou_thres:g}) ---")
    print(
        f"  {'class':12s}{'GT':>6}{'Pred':>6}{'TP':>6}{'FP':>6}{'FN':>6}"
        f"{'P':>8}{'R':>8}{'F1':>8}"
    )

    totals = {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0}
    for cid in sorted(per_cls):
        c = per_cls[cid]
        name = str(coco_gt.cats.get(int(cid), {}).get("name", cid))
        p = _safe_div(c["tp"], c["tp"] + c["fp"])
        r = _safe_div(c["tp"], c["tp"] + c["fn"])
        f1 = _safe_div(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])
        print(
            f"  {name:12s}{c['gt']:>6}{c['pred']:>6}{c['tp']:>6}"
            f"{c['fp']:>6}{c['fn']:>6}{p:>8.3f}{r:>8.3f}{f1:>8.3f}"
        )
        for key in totals:
            totals[key] += c[key]

    p = _safe_div(totals["tp"], totals["tp"] + totals["fp"])
    r = _safe_div(totals["tp"], totals["tp"] + totals["fn"])
    f1 = _safe_div(2 * totals["tp"], 2 * totals["tp"] + totals["fp"] + totals["fn"])
    print(
        f"  {'ALL':12s}{totals['gt']:>6}{totals['pred']:>6}{totals['tp']:>6}"
        f"{totals['fp']:>6}{totals['fn']:>6}{p:>8.3f}{r:>8.3f}{f1:>8.3f}"
    )


# ============================================================================
# 主流程
# ============================================================================

def run_inference_and_evaluate(
    onnx_model_path: str,
    images_dir: str,
    annotations_json: str,
    output_results_json: str = "detections.json",
    input_size: Tuple[int, int] = (640, 640),
    batch_size: int = 1,
    conf_thres: float = 0.001,
    iou_thres: float = 0.65,
    max_det: int = 300,
    eval_conf: float = 0.25,
    eval_iou: float = 0.5,
    output_format: str = "full",
    device: str = "auto",
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    assert batch_size == 1, "当前只支持 batch_size=1"

    ann_path = Path(annotations_json)
    if not ann_path.is_file():
        raise FileNotFoundError(f"标注文件不存在: {ann_path}")
    if not Path(onnx_model_path).is_file():
        raise FileNotFoundError(f"ONNX 模型不存在: {onnx_model_path}")

    coco_gt = COCO(str(ann_path))
    image_ids = list(coco_gt.getImgIds())
    if limit is not None and limit > 0:
        image_ids = image_ids[:limit]
    print(f"Found {len(image_ids)} images in validation set.")

    available = ort.get_available_providers()
    if device == "cpu" or "CUDAExecutionProvider" not in available:
        providers = ["CPUExecutionProvider"]
    else:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    ort_session = ort.InferenceSession(str(onnx_model_path), providers=providers)
    input_name = ort_session.get_inputs()[0].name
    print(f"ONNX model loaded. Input: {input_name}")
    print("Execution Provider:", ort_session.get_providers())

    num_classes = len(coco_gt.dataset.get("categories", [])) or None
    results: List[Dict[str, Any]] = []

    for img_id in tqdm(image_ids, desc="Inference"):
        img_info = coco_gt.loadImgs(int(img_id))[0]
        img_path = Path(images_dir) / str(img_info["file_name"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found: {img_path}")

        img_tensor, meta = preprocess_image(img_path, input_size)
        img_input = np.expand_dims(img_tensor, axis=0)

        ort_outs = ort_session.run(None, {input_name: img_input})
        detections = postprocess_yolo(
            ort_outs[0],
            meta,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            num_classes=num_classes,
        )

        for x1, y1, x2, y2, score, cls_id in detections:
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            results.append({
                "image_id": int(img_id),
                "category_id": int(cls_id),
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(score),
            })

    annotations = build_coco_annotations(results)
    out_path = Path(output_results_json)
    write_predictions_json(
        out_path, coco_gt, annotations, output_format,
        onnx_model_path, conf_thres, iou_thres,
    )
    print(f"\nSaved {len(annotations)} detections to {out_path.resolve()}")
    if output_format == "full":
        print("格式: 完整 COCO（images/categories/annotations），"
              "可直接用于 check_dataset.py --coco-json")

    summary: Dict[str, Any] = {
        "output": str(out_path.resolve()),
        "num_detections": len(annotations),
        "num_images": len(image_ids),
    }

    if not annotations:
        print("[WARN] 没有检测结果，跳过指标计算。")
        return summary

    # 用于评估的列表（避免 loadRes 修改原 annotations）
    eval_results = [
        {
            "image_id": a["image_id"],
            "category_id": a["category_id"],
            "bbox": a["bbox"],
            "score": a["score"],
        }
        for a in annotations
    ]

    coco_dt = coco_gt.loadRes(eval_results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.params.imgIds = [int(i) for i in image_ids]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    print_coco_metrics(coco_eval, coco_gt, img_ids=image_ids)

    per_cls = evaluate_at_threshold(
        coco_gt, eval_results,
        conf_thres=eval_conf,
        iou_thres=eval_iou,
        img_ids=image_ids,
    )
    print_threshold_metrics(coco_gt, per_cls, eval_conf, eval_iou)

    summary.update({
        "coco_stats": [float(v) for v in coco_eval.stats],
        "eval_conf": eval_conf,
        "eval_iou": eval_iou,
    })

    print("\n--- 下一步 ---")
    print(f'  python check_dataset.py --coco-json "{out_path}" '
          f'--pred-split val --eval --no-launch')
    print(f'  python onnx_fp_fn/analyze_fp_fn.py --pred "{out_path}" '
          f'--gt-coco "{ann_path}" --split val')

    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8 ONNX 推理 + COCO 指标 + 生成 check_dataset.py 可用 JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python filter/pycocotools_test.py
  python filter/pycocotools_test.py --limit 20
  python filter/pycocotools_test.py --conf 0.001 --eval-conf 0.25
  python filter/pycocotools_test.py --format result --output old_detections.json
        """,
    )
    parser.add_argument("--onnx", type=str,
                        default=r"D:\CV_FILE\models\yolov8s.onnx",
                        help="ONNX 模型路径")
    parser.add_argument("--images", type=str,
                        default=r"D:\CV_FILE\my_FILE\CV_yolov8\datasets\Data_DeepPCB_YOLO\images\val",
                        help="验证集图片目录")
    parser.add_argument("--ann", type=str,
                        default=r"D:\CV_FILE\my_FILE\CV_yolov8\datasets\Data_DeepPCB_YOLO\images\val_coco.json",
                        help="COCO 标注 JSON")
    parser.add_argument("--output", type=str, default=r"D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\onnx_fp_fn\detections.json",
                        help="输出 JSON（默认 detections.json）")
    parser.add_argument("--format", choices=["full", "result"], default="full",
                        help="full=完整 COCO（check_dataset.py 可用）；"
                             "result=裸 COCO result 列表")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="模型输入尺寸，默认 640")
    parser.add_argument("--conf", type=float, default=0.001,
                        help="推理/NMS 置信度阈值；算 mAP 建议 0.001")
    parser.add_argument("--iou", type=float, default=0.65,
                        help="NMS IoU 阈值，默认 0.65")
    parser.add_argument("--max-det", type=int, default=300,
                        help="每张图最多保留的检测框数，默认 300")
    parser.add_argument("--eval-conf", type=float, default=0.25,
                        help="固定阈值指标的 conf，默认 0.25")
    parser.add_argument("--eval-iou", type=float, default=0.5,
                        help="固定阈值指标的 IoU，默认 0.5")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="推理设备，默认 auto（有 CUDA 就用 CUDA）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只跑前 N 张图，便于快速验证")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_inference_and_evaluate(
        onnx_model_path=args.onnx,
        images_dir=args.images,
        annotations_json=args.ann,
        output_results_json=args.output,
        input_size=(args.imgsz, args.imgsz),
        batch_size=1,
        conf_thres=args.conf,
        iou_thres=args.iou,
        max_det=args.max_det,
        eval_conf=args.eval_conf,
        eval_iou=args.eval_iou,
        output_format=args.format,
        device=args.device,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
