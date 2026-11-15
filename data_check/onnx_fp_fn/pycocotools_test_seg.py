#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv8-seg ONNX -> COCO JSON -> pycocotools 精度 / FP-FN 分析
=============================================================

与 ``pycocotools_test.py`` 的目标检测流程对应，但用于**实例分割**：

1. letterbox 预处理
2. ONNX 推理，解析 ``output0``（检测头）和 ``output1``（mask proto）
3. mask 系数 x proto -> sigmoid -> 裁剪 letterbox -> 还原原图 -> 二值化
4. 轮廓转 COCO polygon，输出完整 COCO JSON 或裸 result JSON
5. ``COCOeval(iouType="segm")`` 输出 mAP / mAR
6. 固定 conf / mask-IoU 阈值下逐图、逐类、逐检测的 TP/FP/FN 与错误类型
7. CSV：per_image / per_class / per_detection

不修改原来的 ``pycocotools_test.py``。

示例
----
::

    python pycocotools_test_seg.py ^
      --model D:\\models\\yolov8s-seg.onnx ^
      --images D:\\CV_FILE\\datasets\\mini_coco\\val2017 ^
      --ann D:\\CV_FILE\\datasets\\mini_coco\\annotations_coco\\instances_val2017.json ^
      --output-dir D:\\CV_FILE\\my_FILE\\CV_yolov8\\fiftyone_file\\onnx_fp_fn\\outputs\\seg_mini_coco ^
      --limit 20

如果 COCO 类别不是从 0 连续编号（例如 COCO 1..90 且中间有空洞），
必须显式传 ``--category-ids``。默认按 GT categories 的 id 升序映射。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from pycocotools.coco import COCO

from coco_task_common import (
    ann_to_rle,
    build_image_index,
    build_match_records,
    category_names,
    configure_stdio,
    create_session,
    find_image,
    mask_to_polygons,
    match_objects,
    nms_per_class,
    parse_input_size,
    polygons_to_rle,
    preprocess_image,
    print_coco_stats,
    print_threshold_metrics,
    resolve_category_ids,
    rle_area,
    rle_iou,
    run_coco_eval,
    safe_div,
    summarize_match,
    write_coco_json,
    write_match_csvs,
    _as_chw,
)


NUM_MASK_COEFFS = 32


# ---------------------------------------------------------------------------
# 后处理
# ---------------------------------------------------------------------------

def _as_proto(proto: np.ndarray) -> np.ndarray:
    """把 proto 统一成 [32, H, W]。"""
    arr = proto[0] if proto.ndim == 4 else proto
    if arr.ndim != 3:
        raise ValueError(f"proto 维度异常: {proto.shape}")
    if arr.shape[0] == NUM_MASK_COEFFS:
        return arr
    if arr.shape[-1] == NUM_MASK_COEFFS:
        return np.transpose(arr, (2, 0, 1))
    raise ValueError(
        f"proto 形状 {proto.shape} 中找不到 {NUM_MASK_COEFFS} 个 mask 通道"
    )


def _decode_mask(
    prob: np.ndarray,
    meta,
    proto_hw: Tuple[int, int],
    bbox_xywh_input: Sequence[float],
    mask_thres: float,
    crop_by_bbox: bool,
) -> Optional[np.ndarray]:
    """proto 分辨率 logits -> 原图二值 mask。"""
    ph, pw = proto_hw
    sx = pw / float(meta.input_w)
    sy = ph / float(meta.input_h)

    x1 = int(np.floor(meta.left * sx))
    x2 = int(np.ceil((meta.left + meta.new_w) * sx))
    y1 = int(np.floor(meta.top * sy))
    y2 = int(np.ceil((meta.top + meta.new_h) * sy))
    x1 = max(0, min(pw - 1, x1))
    y1 = max(0, min(ph - 1, y1))
    x2 = max(x1 + 1, min(pw, x2))
    y2 = max(y1 + 1, min(ph, y2))

    content = prob.reshape(ph, pw)[y1:y2, x1:x2]
    content = cv2.resize(
        content.astype(np.float32), (meta.w0, meta.h0),
        interpolation=cv2.INTER_LINEAR,
    )
    mask = content > float(mask_thres)

    if crop_by_bbox:
        bx, by, bw, bh = [float(v) for v in bbox_xywh_input[:4]]
        ox1 = int(np.floor((bx - meta.left) / meta.r))
        oy1 = int(np.floor((by - meta.top) / meta.r))
        ox2 = int(np.ceil((bx + bw - meta.left) / meta.r))
        oy2 = int(np.ceil((by + bh - meta.top) / meta.r))
        ox1 = max(0, min(meta.w0, ox1))
        oy1 = max(0, min(meta.h0, oy1))
        ox2 = max(ox1, min(meta.w0, ox2))
        oy2 = max(oy1, min(meta.h0, oy2))
        cropped = np.zeros_like(mask)
        if ox2 > ox1 and oy2 > oy1:
            cropped[oy1:oy2, ox1:ox2] = mask[oy1:oy2, ox1:ox2]
        mask = cropped
    return mask


def postprocess_seg(
    pred: np.ndarray,
    proto: np.ndarray,
    meta,
    num_classes: int,
    category_ids: Sequence[int],
    cat_names: Optional[Dict[int, str]] = None,
    conf_thres: float = 0.001,
    nms_iou: float = 0.7,
    max_det: int = 300,
    mask_thres: float = 0.5,
    min_mask_area: float = 4.0,
    crop_mask_bbox: bool = True,
) -> List[Dict[str, Any]]:
    """YOLOv8-seg 输出 -> 检测列表（含 polygon）。"""
    cat_names = cat_names or {}
    p = _as_chw(pred).astype(np.float32)
    expected = 4 + int(num_classes) + NUM_MASK_COEFFS
    if p.shape[0] != expected:
        raise ValueError(
            f"模型输出通道={p.shape[0]}，但期望 4+nc+32={expected}；"
            f"请检查 --num-classes（当前 {num_classes}）或模型类型"
        )

    boxes_cxcywh = p[:4].T
    cls_scores = p[4:4 + num_classes].T
    cls_idx = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_idx.size), cls_idx]

    cx, cy, bw, bh = boxes_cxcywh.T
    valid = (bw > 0) & (bh > 0)
    keep = (scores >= float(conf_thres)) & valid
    keep_idx = np.where(keep)[0]
    if keep_idx.size == 0:
        return []

    boxes_xywh = np.stack(
        [cx[keep_idx] - bw[keep_idx] / 2.0,
         cy[keep_idx] - bh[keep_idx] / 2.0,
         bw[keep_idx], bh[keep_idx]],
        axis=1,
    ).astype(np.float32)

    nms_keep = nms_per_class(
        boxes_xywh,
        scores[keep_idx],
        cls_idx[keep_idx],
        conf_thres=float(conf_thres),
        iou_thres=float(nms_iou),
    )
    if nms_keep.size == 0:
        return []
    selected = keep_idx[nms_keep]
    boxes_selected = boxes_xywh[nms_keep]
    order = np.argsort(-scores[selected])[:int(max_det)]
    selected = selected[order]
    boxes_selected = boxes_selected[order]

    proto_arr = _as_proto(proto).astype(np.float32)
    coeffs = p[4 + num_classes:4 + num_classes + NUM_MASK_COEFFS, selected].T
    flat = proto_arr.reshape(NUM_MASK_COEFFS, -1)
    logits = coeffs @ flat
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))

    ph, pw = proto_arr.shape[1], proto_arr.shape[2]
    detections: List[Dict[str, Any]] = []
    for row, idx in enumerate(selected):
        cls_i = int(cls_idx[idx])
        label = int(category_ids[cls_i])
        bbox_in = boxes_selected[row]
        mask = _decode_mask(
            probs[row], meta, (ph, pw), bbox_in,
            mask_thres=mask_thres, crop_by_bbox=crop_mask_bbox,
        )
        if mask is None or not np.any(mask):
            continue
        area = float(np.count_nonzero(mask))
        if area < float(min_mask_area):
            continue
        polygons = mask_to_polygons(mask, min_area=float(min_mask_area))
        if not polygons:
            continue

        ys, xs = np.nonzero(mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bbox = [float(x0), float(y0), float(max(1, x1 - x0)), float(max(1, y1 - y0))]
        detections.append({
            "label": label,
            "name": cat_names.get(label, str(label)),
            "score": float(scores[idx]),
            "bbox": bbox,
            "area": area,
            "segmentation": polygons,
            "x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3],
        })
    return detections


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8-seg ONNX 推理 + COCO JSON + pycocotools 精度/FP-FN 分析",
    )
    parser.add_argument("--model", required=True, help="YOLOv8-seg ONNX 路径")
    parser.add_argument("--images", required=True, help="图片目录")
    parser.add_argument("--ann", required=True, help="COCO GT annotation JSON")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    parser.add_argument("--name", default=None, help="输出文件前缀，默认取模型名")

    parser.add_argument("--input-size", default="640", help="640 或 640x640")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--num-classes", type=int, default=None,
                        help="模型类别数；默认从 GT categories 推断")
    parser.add_argument("--category-ids", default=None,
                        help="class_index -> category_id，逗号分隔；COCO 1..90 建议显式传")
    parser.add_argument("--class-names", default=None,
                        help="class_index -> 名称，逗号分隔；默认用 GT categories 名称")

    parser.add_argument("--conf-thres", type=float, default=0.001,
                        help="推理过滤阈值（COCOeval 建议很低）")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--mask-thres", type=float, default=0.5)
    parser.add_argument("--min-mask-area", type=float, default=4.0)
    parser.add_argument("--no-crop-mask-bbox", action="store_true",
                        help="不用检测框裁剪 mask")

    parser.add_argument("--match-conf", type=float, default=0.25,
                        help="固定阈值分析时的置信度阈值")
    parser.add_argument("--match-iou", type=float, default=0.5,
                        help="固定阈值分析时的 mask-IoU 匹配阈值")
    parser.add_argument("--loc-iou", type=float, default=0.1,
                        help="FP 中 localization 的重叠下限")
    parser.add_argument("--small-area-px", type=float, default=1024.0,
                        help="FN 中 small_object 的像素面积阈值")

    parser.add_argument("--format", choices=["full", "result"], default="full",
                        help="full=完整 COCO；result=裸预测列表")
    parser.add_argument("--also-bbox", action="store_true",
                        help="额外跑一次 bbox COCOeval")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 张图")
    parser.add_argument("--image-ids", default=None, help="逗号分隔的 image_id")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="单张图失败时直接退出；默认记录后继续")
    return parser.parse_args(argv)


def _default_output_dir(model: Path, ann: Path) -> Path:
    return Path(__file__).resolve().parent / "outputs" / (
        f"seg_{ann.stem}_{model.stem}"
    )


def _select_outputs(session, outputs):
    names = [o.name for o in session.get_outputs()]
    if "output0" in names and "output1" in names:
        return outputs[names.index("output0")], outputs[names.index("output1")]
    if len(outputs) < 2:
        raise RuntimeError(
            f"seg 模型应至少有 2 个输出，实际 outputs={names}"
        )
    return outputs[0], outputs[1]


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_stdio()
    args = parse_args(argv)

    model_path = Path(args.model)
    ann_path = Path(args.ann)
    images_dir = Path(args.images)
    if not model_path.is_file():
        print(f"[ERROR] 模型不存在: {model_path}")
        return 2
    if not ann_path.is_file():
        print(f"[ERROR] annotation 不存在: {ann_path}")
        return 2
    if not images_dir.is_dir():
        print(f"[ERROR] 图片目录不存在: {images_dir}")
        return 2

    out_dir = Path(args.output_dir) if args.output_dir else _default_output_dir(
        model_path, ann_path
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or model_path.stem
    input_size = parse_input_size(args.input_size)

    print("=" * 78)
    print("YOLOv8-seg ONNX -> COCO JSON -> pycocotools")
    print("=" * 78)
    print(f"model      : {model_path}")
    print(f"images     : {images_dir}")
    print(f"annotation : {ann_path}")
    print(f"output     : {out_dir}")
    print(f"input_size : {input_size}")

    coco_gt = COCO(str(ann_path))
    cat_names = category_names(coco_gt)
    gt_cat_ids = sorted(cat_names)
    num_classes = int(args.num_classes) if args.num_classes else len(gt_cat_ids)
    if num_classes <= 0:
        print("[ERROR] 无法确定类别数")
        return 2

    explicit_ids = None
    if args.category_ids:
        explicit_ids = [int(x.strip()) for x in args.category_ids.split(",") if x.strip()]
    category_ids = resolve_category_ids(coco_gt, num_classes, explicit_ids)

    if args.class_names:
        names = [x.strip() for x in args.class_names.split(",") if x.strip()]
        if len(names) != num_classes:
            print("[ERROR] --class-names 数量与 --num-classes 不一致")
            return 2
        cat_names = {int(cid): names[i] for i, cid in enumerate(category_ids)}

    print(f"num_classes: {num_classes}")
    print("class_index -> category_id:")
    for i, cid in enumerate(category_ids):
        print(f"  {i:3d} -> {cid:4d}  {cat_names.get(cid, '?')}")

    img_ids = coco_gt.getImgIds()
    if args.image_ids:
        wanted = {int(x.strip()) for x in args.image_ids.split(",") if x.strip()}
        img_ids = [i for i in img_ids if int(i) in wanted]
    img_ids = sorted(int(i) for i in img_ids)
    if args.limit:
        img_ids = img_ids[:int(args.limit)]
    if not img_ids:
        print("[ERROR] 没有可处理的图片")
        return 2

    session = create_session(model_path, args.device)
    input_name = session.get_inputs()[0].name
    image_index = build_image_index(images_dir)

    results: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    processed_ids: List[int] = []
    missing_images: List[str] = []
    failed_images: List[Tuple[int, str]] = []
    total_pred = 0
    ann_id = 1
    t0 = time.time()

    for k, img_id in enumerate(img_ids, 1):
        img_info = coco_gt.loadImgs(img_id)[0]
        file_name = img_info["file_name"]
        img_path = find_image(images_dir, file_name, image_index)
        if img_path is None:
            missing_images.append(file_name)
            print(f"[WARN] 找不到图片: {file_name}")
            continue

        try:
            tensor, meta = preprocess_image(img_path, input_size)
            outputs = session.run(None, {input_name: tensor[None, ...]})
            pred, proto = _select_outputs(session, outputs)
            dets = postprocess_seg(
                pred, proto, meta,
                num_classes=num_classes,
                category_ids=category_ids,
                cat_names=cat_names,
                conf_thres=args.conf_thres,
                nms_iou=args.nms_iou,
                max_det=args.max_det,
                mask_thres=args.mask_thres,
                min_mask_area=args.min_mask_area,
                crop_mask_bbox=not args.no_crop_mask_bbox,
            )

            h, w = int(img_info["height"]), int(img_info["width"])
            preds_for_match: List[Dict[str, Any]] = []
            for det in dets:
                ann = {
                    "id": ann_id,
                    "image_id": int(img_id),
                    "category_id": int(det["label"]),
                    "segmentation": det["segmentation"],
                    "bbox": [round(float(v), 2) for v in det["bbox"]],
                    "area": round(float(det["area"]), 2),
                    "score": round(float(det["score"]), 6),
                    "iscrowd": 0,
                }
                ann_id += 1
                results.append(ann)
                rle = polygons_to_rle(det["segmentation"], h, w)
                preds_for_match.append({
                    **det,
                    "rle": rle,
                })

            gts_for_match: List[Dict[str, Any]] = []
            for ann in coco_gt.imgToAnns.get(int(img_id), []):
                try:
                    rle = ann_to_rle(ann, h, w)
                except Exception:
                    continue
                cid = int(ann["category_id"])
                bbox = ann.get("bbox", [0.0, 0.0, 0.0, 0.0])
                area = float(ann.get("area", rle_area(rle)))
                gts_for_match.append({
                    "label": cid,
                    "name": cat_names.get(cid, str(cid)),
                    "rle": rle,
                    "area": area,
                    "iscrowd": int(ann.get("iscrowd", 0)),
                    "x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3],
                })

            match = match_objects(
                preds_for_match,
                gts_for_match,
                iou_fn=lambda p, g: rle_iou(
                    p["rle"], g["rle"], g.get("iscrowd", 0)
                ),
                iou_thr=args.match_iou,
                loc_iou=args.loc_iou,
                small_area_px=args.small_area_px,
            )
            records.append(build_match_records(
                match, preds_for_match, gts_for_match,
                image=file_name, image_id=int(img_id),
            ))
            processed_ids.append(int(img_id))
            total_pred += len(dets)
            print(
                f"[{k:>4}/{len(img_ids)}] image_id={img_id:<8} "
                f"gt={len(gts_for_match):>4} pred={len(dets):>4} "
                f"TP={match['tp']:>4} FP={match['fp']:>4} FN={match['fn']:>4}"
            )
        except Exception as exc:
            failed_images.append((int(img_id), repr(exc)))
            print(f"[ERROR] image_id={img_id} {file_name}: {exc!r}")
            if args.strict:
                raise

    elapsed = time.time() - t0
    print("\n" + "=" * 78)
    print("推理完成")
    print("=" * 78)
    print(f"处理图片      : {len(processed_ids)} / {len(img_ids)}")
    print(f"缺失图片      : {len(missing_images)}")
    print(f"失败图片      : {len(failed_images)}")
    print(f"预测实例数    : {len(results)}")
    print(f"耗时          : {elapsed:.1f}s "
          f"({elapsed / max(len(processed_ids), 1):.2f}s/图)")

    info = {
        "model": str(model_path),
        "images": str(images_dir),
        "annotation": str(ann_path),
        "input_size": list(input_size),
        "num_classes": num_classes,
        "category_ids": [int(v) for v in category_ids],
        "conf_thres": args.conf_thres,
        "nms_iou": args.nms_iou,
        "mask_thres": args.mask_thres,
        "num_images": len(processed_ids),
        "num_predictions": len(results),
        "elapsed_sec": round(elapsed, 3),
    }
    json_path = out_dir / f"predictions_seg_{name}.json"
    write_coco_json(
        json_path, coco_gt, results, args.format, info,
        image_ids=processed_ids,
    )
    print(f"COCO JSON     : {json_path}")

    if results:
        try:
            ev = run_coco_eval(coco_gt, results, "segm", processed_ids)
            print_coco_stats(ev, "COCOeval segm")
        except Exception as exc:
            print(f"[WARN] COCOeval segm 失败: {exc!r}")
        if args.also_bbox:
            try:
                evb = run_coco_eval(coco_gt, results, "bbox", processed_ids)
                print_coco_stats(evb, "COCOeval bbox")
            except Exception as exc:
                print(f"[WARN] COCOeval bbox 失败: {exc!r}")
    else:
        print("[WARN] 没有预测结果，跳过 COCOeval")

    if records:
        summary = summarize_match(records)
        print_threshold_metrics(
            summary, cat_names, args.match_conf, "mask-IoU", args.match_iou
        )
        if not args.no_csv:
            paths = write_match_csvs(
                records, out_dir, prefix="seg", split=ann_path.stem,
                config_tag=f"conf{args.match_conf:g}_iou{args.match_iou:g}",
                cat_names=cat_names,
            )
            print("\nCSV:")
            for key, path in paths.items():
                print(f"  {key:14s}: {path}")
        summary_path = out_dir / f"summary_seg_{name}.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({
                "info": info,
                "threshold_summary": summary,
                "missing_images": missing_images,
                "failed_images": failed_images,
            }, f, ensure_ascii=False, indent=2)
        print(f"summary JSON  : {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
