#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv8-pose ONNX -> COCO JSON -> pycocotools 精度 / FP-FN 分析
==============================================================

与 ``pycocotools_test.py`` 的目标检测流程对应，但用于**姿态估计**：

1. letterbox 预处理
2. ONNX 推理，解析 YOLOv8-pose 的 ``[1, 4+nc+3K, 8400]``
3. 框 / 类别分数 / 关键点 (x, y, conf) 去 letterbox，还原原图
4. 输出 COCO keypoints JSON（完整 COCO 或裸 result JSON）
5. ``COCOeval(iouType="keypoints")`` 输出 AP / AR
6. 固定 conf / OKS 阈值下逐图、逐类、逐检测的 TP/FP/FN 与错误类型
7. CSV：per_image / per_class / per_detection

不修改原来的 ``pycocotools_test.py``。

示例
----
::

    python pycocotools_test_pose.py ^
      --model D:\\models\\yolov8s-pose.onnx ^
      --images D:\\CV_FILE\\datasets\\mini_coco\\val2017 ^
      --ann D:\\CV_FILE\\datasets\\mini_coco\\annotations_coco\\person_keypoints_val2017.json ^
      --output-dir D:\\CV_FILE\\my_FILE\\CV_yolov8\\fiftyone_file\\onnx_fp_fn\\outputs\\pose_mini_coco ^
      --limit 20

COCO person_keypoints 的 category_id 是 1（不是 0）。默认按 GT categories
的 id 升序映射；如模型 class index 与 category_id 不同，用 ``--category-ids``
显式指定。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pycocotools.coco import COCO

from coco_task_common import (
    COCO17_SIGMAS,
    build_image_index,
    build_match_records,
    category_names,
    configure_stdio,
    create_session,
    find_image,
    match_objects,
    nms_per_class,
    oks,
    parse_input_size,
    parse_sigmas,
    preprocess_image,
    print_coco_stats,
    print_threshold_metrics,
    resolve_category_ids,
    run_coco_eval,
    safe_div,
    summarize_match,
    write_coco_json,
    write_match_csvs,
    _as_chw,
)


# ---------------------------------------------------------------------------
# 后处理
# ---------------------------------------------------------------------------

def postprocess_pose(
    pred: np.ndarray,
    meta,
    num_classes: int,
    category_ids: Sequence[int],
    cat_names: Optional[Dict[int, str]] = None,
    conf_thres: float = 0.001,
    nms_iou: float = 0.7,
    max_det: int = 300,
    kpt_conf: float = 0.25,
    num_keypoints: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """YOLOv8-pose 输出 -> (检测列表, 关键点数 K)。"""
    cat_names = cat_names or {}
    p = _as_chw(pred).astype(np.float32)
    base = 4 + int(num_classes)
    if p.shape[0] <= base:
        raise ValueError(f"pose 模型输出通道异常: {p.shape[0]}")
    rem = int(p.shape[0]) - base
    if rem % 3 != 0:
        raise ValueError(
            f"pose 输出通道={p.shape[0]}，4+nc={base}，剩余 {rem} 不能被 3 整除"
        )
    k = rem // 3
    if num_keypoints is not None and int(num_keypoints) != k:
        raise ValueError(
            f"模型关键点数={k}，但 --num-keypoints={num_keypoints} 不一致"
        )

    boxes_cxcywh = p[:4].T
    cls_scores = p[4:base].T
    cls_idx = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_idx.size), cls_idx]
    kpt_raw = p[base:].T.reshape(-1, k, 3)

    cx, cy, bw, bh = boxes_cxcywh.T
    valid = (bw > 0) & (bh > 0)
    keep = (scores >= float(conf_thres)) & valid
    keep_idx = np.where(keep)[0]
    if keep_idx.size == 0:
        return [], k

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
        return [], k
    selected = keep_idx[nms_keep]
    boxes_selected = boxes_xywh[nms_keep]
    order = np.argsort(-scores[selected])[:int(max_det)]
    selected = selected[order]
    boxes_selected = boxes_selected[order]

    detections: List[Dict[str, Any]] = []
    r = float(meta.r)
    for row, idx in enumerate(selected):
        cls_i = int(cls_idx[idx])
        label = int(category_ids[cls_i])

        pts = kpt_raw[idx].copy()
        pts[:, 0] = (pts[:, 0] - float(meta.left)) / r
        pts[:, 1] = (pts[:, 1] - float(meta.top)) / r
        pts[:, 0] = np.clip(pts[:, 0], 0.0, max(meta.w0 - 1, 0))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, max(meta.h0 - 1, 0))
        pts[:, 2] = np.where(pts[:, 2] >= float(kpt_conf), 2.0, 0.0)
        flat_kpts = [round(float(v), 2) for v in pts.reshape(-1)]

        bx, by, bw_, bh_ = [float(v) for v in boxes_selected[row]]
        x1 = (bx - float(meta.left)) / r
        y1 = (by - float(meta.top)) / r
        x2 = (bx + bw_ - float(meta.left)) / r
        y2 = (by + bh_ - float(meta.top)) / r
        x1 = min(max(x1, 0.0), max(meta.w0 - 1, 0))
        y1 = min(max(y1, 0.0), max(meta.h0 - 1, 0))
        x2 = min(max(x2, x1 + 1.0), float(meta.w0))
        y2 = min(max(y2, y1 + 1.0), float(meta.h0))
        bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
        num_kpts = int(np.count_nonzero(pts[:, 2] > 0))

        detections.append({
            "label": label,
            "name": cat_names.get(label, str(label)),
            "score": float(scores[idx]),
            "bbox": bbox,
            "area": float(bbox[2] * bbox[3]),
            "keypoints": flat_kpts,
            "num_keypoints": num_kpts,
            "x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3],
        })
    return detections, k


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8-pose ONNX 推理 + COCO JSON + pycocotools 精度/FP-FN 分析",
    )
    parser.add_argument("--model", required=True, help="YOLOv8-pose ONNX 路径")
    parser.add_argument("--images", required=True, help="图片目录")
    parser.add_argument("--ann", required=True, help="COCO keypoints GT JSON")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    parser.add_argument("--name", default=None, help="输出文件前缀，默认取模型名")

    parser.add_argument("--input-size", default="640", help="640 或 640x640")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--num-keypoints", type=int, default=None)
    parser.add_argument("--category-ids", default=None,
                        help="class_index -> category_id，逗号分隔")
    parser.add_argument("--class-names", default=None,
                        help="class_index -> 名称，逗号分隔")
    parser.add_argument("--sigmas", default="coco17",
                        help="coco17 或逗号分隔的 sigma 列表")

    parser.add_argument("--conf-thres", type=float, default=0.001,
                        help="推理过滤阈值（COCOeval 建议很低）")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--kpt-conf", type=float, default=0.25,
                        help="关键点可见置信度阈值，>= 记为 v=2")

    parser.add_argument("--match-conf", type=float, default=0.25,
                        help="固定阈值分析时的置信度阈值")
    parser.add_argument("--match-iou", type=float, default=0.5,
                        help="固定阈值分析时的 OKS 匹配阈值")
    parser.add_argument("--loc-iou", type=float, default=0.1,
                        help="FP 中 localization 的 OKS 下限")
    parser.add_argument("--small-area-px", type=float, default=1024.0,
                        help="FN 中 small_object 的 GT 像素面积阈值")

    parser.add_argument("--format", choices=["full", "result"], default="full")
    parser.add_argument("--also-bbox", action="store_true",
                        help="额外跑一次 bbox COCOeval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--image-ids", default=None)
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args(argv)


def _default_output_dir(model: Path, ann: Path) -> Path:
    return Path(__file__).resolve().parent / "outputs" / (
        f"pose_{ann.stem}_{model.stem}"
    )


def _infer_keypoint_count(coco_gt: COCO) -> Optional[int]:
    for cat in coco_gt.dataset.get("categories", []):
        kps = cat.get("keypoints")
        if kps:
            return len(kps)
    for ann in coco_gt.dataset.get("annotations", []):
        kps = ann.get("keypoints")
        if kps:
            return len(kps) // 3
    return None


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
    print("YOLOv8-pose ONNX -> COCO JSON -> pycocotools")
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

    k_from_gt = _infer_keypoint_count(coco_gt)
    k_expect = int(args.num_keypoints) if args.num_keypoints else k_from_gt
    if k_expect is None:
        print("[ERROR] 无法从 GT 推断关键点数，请传 --num-keypoints")
        return 2
    sigmas = parse_sigmas(args.sigmas, k_expect)

    print(f"num_classes: {num_classes}")
    print(f"num_keypoints: {k_expect}")
    print(f"sigmas: {np.round(sigmas, 4).tolist()}")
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
    ann_id = 1
    t0 = time.time()
    k_model: Optional[int] = None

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
            if len(outputs) < 1:
                raise RuntimeError("pose 模型没有输出")
            dets, k_model = postprocess_pose(
                outputs[0], meta,
                num_classes=num_classes,
                category_ids=category_ids,
                cat_names=cat_names,
                conf_thres=args.conf_thres,
                nms_iou=args.nms_iou,
                max_det=args.max_det,
                kpt_conf=args.kpt_conf,
                num_keypoints=k_expect,
            )

            preds_for_match: List[Dict[str, Any]] = []
            for det in dets:
                ann = {
                    "id": ann_id,
                    "image_id": int(img_id),
                    "category_id": int(det["label"]),
                    "keypoints": det["keypoints"],
                    "num_keypoints": int(det["num_keypoints"]),
                    "bbox": [round(float(v), 2) for v in det["bbox"]],
                    "area": round(float(det["area"]), 2),
                    "score": round(float(det["score"]), 6),
                    "iscrowd": 0,
                }
                ann_id += 1
                results.append(ann)
                preds_for_match.append(det)

            gts_for_match: List[Dict[str, Any]] = []
            for ann in coco_gt.imgToAnns.get(int(img_id), []):
                kps = ann.get("keypoints")
                if not kps:
                    continue
                cid = int(ann["category_id"])
                bbox = ann.get("bbox", [0.0, 0.0, 0.0, 0.0])
                area = float(ann.get("area", bbox[2] * bbox[3]))
                gts_for_match.append({
                    "label": cid,
                    "name": cat_names.get(cid, str(cid)),
                    "keypoints": [float(v) for v in kps],
                    "area": area,
                    "x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3],
                })

            match = match_objects(
                preds_for_match,
                gts_for_match,
                iou_fn=lambda p, g: oks(
                    p["keypoints"], g["keypoints"], g["area"], sigmas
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
    print(f"模型关键点数  : {k_model}")
    print(f"耗时          : {elapsed:.1f}s "
          f"({elapsed / max(len(processed_ids), 1):.2f}s/图)")

    info = {
        "model": str(model_path),
        "images": str(images_dir),
        "annotation": str(ann_path),
        "input_size": list(input_size),
        "num_classes": num_classes,
        "num_keypoints": k_expect,
        "category_ids": [int(v) for v in category_ids],
        "sigmas": [float(v) for v in sigmas],
        "conf_thres": args.conf_thres,
        "nms_iou": args.nms_iou,
        "kpt_conf": args.kpt_conf,
        "num_images": len(processed_ids),
        "num_predictions": len(results),
        "elapsed_sec": round(elapsed, 3),
    }
    json_path = out_dir / f"predictions_pose_{name}.json"
    write_coco_json(
        json_path, coco_gt, results, args.format, info,
        image_ids=processed_ids,
    )
    print(f"COCO JSON     : {json_path}")

    if results:
        try:
            ev = run_coco_eval(
                coco_gt, results, "keypoints", processed_ids,
                kpt_sigmas=sigmas,
            )
            print_coco_stats(ev, "COCOeval keypoints (OKS)")
        except Exception as exc:
            print(f"[WARN] COCOeval keypoints 失败: {exc!r}")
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
            summary, cat_names, args.match_conf, "OKS", args.match_iou
        )
        if not args.no_csv:
            paths = write_match_csvs(
                records, out_dir, prefix="pose", split=ann_path.stem,
                config_tag=f"conf{args.match_conf:g}_oks{args.match_iou:g}",
                cat_names=cat_names,
            )
            print("\nCSV:")
            for key, path in paths.items():
                print(f"  {key:14s}: {path}")
        summary_path = out_dir / f"summary_pose_{name}.json"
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
