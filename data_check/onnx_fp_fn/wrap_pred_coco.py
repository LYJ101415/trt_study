#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把 COCO result 格式的预测文件包装成完整 COCO 字典
=================================================

背景
----
pycocotools_test.py 的旧版本输出 COCO result 格式的**裸列表**：

    [
      {"image_id": 1, "category_id": 0, "bbox": [x, y, w, h], "score": 0.93},
      ...
    ]

修复版 pycocotools_test.py 默认直接输出完整 COCO；但如果你手里仍是旧版
裸列表，或者想重新校验/过滤一份预测，本脚本可以继续使用。

check_dataset.py 的 --coco-json 需要完整 COCO 字典：

    {"images": [...], "categories": [...], "annotations": [...]}

本脚本以 GT 的 COCO JSON 为模板，保留其中的 images / categories，
把 annotations 替换成预测结果，生成可直接用于：

    python check_dataset.py --coco-json pred_val.json --pred-split val --eval --no-launch

的预测文件。

用法
----
    # 默认读取 D:\\CV_FILE\\detections.json 和 val_coco.json
    python onnx_fp_fn/wrap_pred_coco.py

    # 自定义输入输出
    python onnx_fp_fn/wrap_pred_coco.py \
        --pred D:/CV_FILE/detections.json \
        --gt D:/CV_FILE/my_FILE/CV_yolov8/datasets/Data_DeepPCB_YOLO/images/val_coco.json \
        --output onnx_fp_fn/pred_val.json

    # 只保留 score >= 0.25 的预测
    python onnx_fp_fn/wrap_pred_coco.py --min-score 0.25

    # 只检查不写文件
    python onnx_fp_fn/wrap_pred_coco.py --check-only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


HERE = Path(__file__).resolve().parent
DEFAULT_PRED = Path(r"D:\CV_FILE\detections.json")
DEFAULT_GT = Path(
    r"D:\CV_FILE\my_FILE\CV_yolov8\datasets\Data_DeepPCB_YOLO\images\val_coco.json"
)
DEFAULT_OUTPUT = HERE / "pred_val.json"


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def extract_predictions(data: Any) -> List[Dict[str, Any]]:
    """兼容裸列表和已包装过的 COCO 字典。"""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        anns = data.get("annotations")
        if anns is None:
            anns = data.get("detections")
        if isinstance(anns, list):
            return anns
    raise ValueError(
        "预测文件既不是 COCO result 列表，也没有 annotations/detections 字段"
    )


def is_coco_dataset(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("images"), list)
        and isinstance(data.get("categories"), list)
    )


def validate_and_clean(
    preds: Sequence[Dict[str, Any]],
    gt: Dict[str, Any],
    min_score: float,
    strict: bool,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """校验 image_id/category_id/bbox，返回清洗后的预测和统计信息。"""
    image_ids = {int(im["id"]) for im in gt["images"] if "id" in im}
    category_ids = {int(c["id"]) for c in gt["categories"] if "id" in c}

    cleaned: List[Dict[str, Any]] = []
    stats = {
        "input": len(preds),
        "below_min_score": 0,
        "unknown_image_id": 0,
        "unknown_category_id": 0,
        "bad_bbox": 0,
        "out_of_bounds": 0,
        "no_score": 0,
    }
    unknown_images: Counter = Counter()
    unknown_categories: Counter = Counter()

    # 图片宽高，用于越界检查
    image_wh = {
        int(im["id"]): (float(im.get("width") or 0), float(im.get("height") or 0))
        for im in gt["images"]
        if "id" in im
    }

    for i, p in enumerate(preds, start=1):
        try:
            score = float(p.get("score", 0.0))
        except Exception:
            score = 0.0
        if "score" not in p:
            stats["no_score"] += 1
        if score < min_score:
            stats["below_min_score"] += 1
            continue

        try:
            image_id = int(p["image_id"])
            category_id = int(p["category_id"])
        except Exception:
            stats["bad_bbox"] += 1
            continue

        if image_id not in image_ids:
            stats["unknown_image_id"] += 1
            unknown_images[image_id] += 1
            if strict:
                raise ValueError(f"第 {i} 条预测的 image_id={image_id} 不在 images 中")
            continue
        if category_id not in category_ids:
            stats["unknown_category_id"] += 1
            unknown_categories[category_id] += 1
            if strict:
                raise ValueError(
                    f"第 {i} 条预测的 category_id={category_id} 不在 categories 中"
                )
            continue

        bbox = p.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            stats["bad_bbox"] += 1
            continue
        try:
            x, y, w, h = (float(v) for v in bbox)
        except Exception:
            stats["bad_bbox"] += 1
            continue
        if w <= 0 or h <= 0:
            stats["bad_bbox"] += 1
            continue

        # 轻微越界常见于反 letterbox 的浮点误差，这里不裁剪，只统计
        iw, ih = image_wh.get(image_id, (0.0, 0.0))
        if iw > 0 and ih > 0:
            if x < -0.5 or y < -0.5 or x + w > iw + 0.5 or y + h > ih + 0.5:
                stats["out_of_bounds"] += 1

        rec = {
            "id": len(cleaned) + 1,
            "image_id": image_id,
            "category_id": category_id,
            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
            "area": round(w * h, 2),
            "iscrowd": 0,
        }
        # 没有 score 的条目保持无 score，便于 check_dataset 当 GT；但这里应全是预测
        if "score" in p:
            rec["score"] = round(score, 6)
        cleaned.append(rec)

    stats.update(
        {
            "kept": len(cleaned),
            "unknown_images": dict(unknown_images.most_common(10)),
            "unknown_categories": dict(unknown_categories.most_common(10)),
        }
    )
    return cleaned, stats


def print_summary(
    gt: Dict[str, Any],
    cleaned: Sequence[Dict[str, Any]],
    stats: Dict[str, Any],
    min_score: float,
) -> None:
    cat_name = {int(c["id"]): str(c.get("name", c["id"])) for c in gt["categories"]}
    scores = [p["score"] for p in cleaned if "score" in p]
    per_cat = Counter(int(p["category_id"]) for p in cleaned)
    per_img = Counter(int(p["image_id"]) for p in cleaned)

    print("\n--- 校验统计 ---")
    print(f"输入预测      : {stats['input']}")
    print(f"保留预测      : {stats['kept']}  (score >= {min_score:g})")
    print(f"低于阈值丢弃  : {stats['below_min_score']}")
    print(f"未知 image_id : {stats['unknown_image_id']} {stats['unknown_images'] or ''}")
    print(f"未知 category : {stats['unknown_category_id']} {stats['unknown_categories'] or ''}")
    print(f"非法 bbox     : {stats['bad_bbox']}")
    print(f"明显越界 bbox : {stats['out_of_bounds']}（保留，仅提示）")
    if stats["no_score"]:
        print(f"缺少 score    : {stats['no_score']}")

    print("\n--- 预测分布 ---")
    print(f"覆盖图片      : {len(per_img)} / {len(gt['images'])}")
    if per_img:
        print(f"每图预测数    : min={min(per_img.values())}, "
              f"max={max(per_img.values())}, "
              f"mean={sum(per_img.values()) / len(per_img):.1f}")
    if scores:
        for t in (0.001, 0.1, 0.25, 0.5, 0.7):
            print(f"  score >= {t:<5g}: {sum(s >= t for s in scores)}")

    print("\n--- 逐类预测数 ---")
    for cid in sorted(cat_name):
        print(f"  {cid} {cat_name[cid]:<10s}: {per_cat.get(cid, 0)}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="把 COCO result 预测列表包装成完整 COCO 字典",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python onnx_fp_fn/wrap_pred_coco.py
  python onnx_fp_fn/wrap_pred_coco.py --min-score 0.25
  python onnx_fp_fn/wrap_pred_coco.py --check-only
        """,
    )
    p.add_argument("--pred", type=Path, default=DEFAULT_PRED,
                   help=f"预测文件（裸列表或完整 COCO），默认 {DEFAULT_PRED}")
    p.add_argument("--gt", type=Path, default=DEFAULT_GT,
                   help=f"GT 的 COCO JSON，默认 {DEFAULT_GT}")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"输出文件，默认 {DEFAULT_OUTPUT}")
    p.add_argument("--min-score", type=float, default=0.0,
                   help="只保留 score >= 该值的预测；算 mAP 建议 0（默认），"
                        "看误检漏检建议 0.25")
    p.add_argument("--strict", action="store_true",
                   help="遇到未知 image_id/category_id 直接报错（默认跳过并统计）")
    p.add_argument("--check-only", action="store_true",
                   help="只做校验和统计，不写输出文件")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.pred.is_file():
        print(f"[FATAL] 预测文件不存在: {args.pred}")
        return 2
    if not args.gt.is_file():
        print(f"[FATAL] GT COCO 文件不存在: {args.gt}")
        return 2

    gt = load_json(args.gt)
    if not is_coco_dataset(gt):
        print(f"[FATAL] {args.gt} 不是完整 COCO（缺少 images/categories）")
        return 2

    raw = load_json(args.pred)
    try:
        preds = extract_predictions(raw)
    except ValueError as exc:
        print(f"[FATAL] {exc}")
        return 2

    print(f"[输入] 预测: {args.pred}")
    print(f"[输入] GT  : {args.gt}")
    print(f"[输入] GT 图片/标注: {len(gt['images'])} / {len(gt.get('annotations', []))}")

    cleaned, stats = validate_and_clean(
        preds, gt, min_score=args.min_score, strict=args.strict
    )
    print_summary(gt, cleaned, stats, args.min_score)

    if args.check_only:
        print("\n[check-only] 未写输出文件")
        return 0

    out = {
        "info": {
            "description": "Predictions wrapped for check_dataset.py --coco-json",
            "source": str(args.pred.resolve()),
            "gt_source": str(args.gt.resolve()),
            "min_score": args.min_score,
            "num_images": len(gt["images"]),
            "num_categories": len(gt["categories"]),
            "num_annotations": len(cleaned),
        },
        "images": gt["images"],
        "categories": gt["categories"],
        "annotations": cleaned,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[输出] {args.output}  ({len(cleaned)} 条预测)")
    print("\n下一步（mAP / 混淆矩阵 / eval_tp eval_fp eval_fn）：")
    print(f"  python check_dataset.py --coco-json \"{args.output}\" "
          f"--pred-split val --eval --no-launch")
    print("\n下一步（逐图/逐类误检漏检 + FiftyOne 查看）：")
    print(f"  python onnx_fp_fn/analyze_fp_fn.py --pred \"{args.output}\" "
          f"--gt-coco \"{args.gt}\" --split val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
