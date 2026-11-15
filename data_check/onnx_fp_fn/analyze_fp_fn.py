#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
逐图/逐类误检漏检分析 + FiftyOne 可视化
=========================================

输入
----
1. 预测 JSON：wrap_pred_coco.py 生成的完整 COCO（也兼容裸 COCO result 列表）。
2. GT COCO JSON：用于 image_id -> file_name 映射和类别名。
3. FiftyOne 数据集 deeppcb_yolo 中对应 split 的 ground_truth。

输出
----
CSV（默认写到 onnx_fp_fn/output/）：
    per_image_fp_fn_<split>_conf<C>_iou<I>.csv   逐图 TP/FP/FN
    per_class_fp_fn_<split>_conf<C>_iou<I>.csv   逐类 TP/FP/FN/P/R/F1
    per_detection_fp_fn_<split>_conf<C>_iou<I>.csv  每个预测/漏检框明细

FiftyOne：
    样本级字段：tp_count / fp_count / fn_count / pred_count / gt_count
    predictions 检测级属性：match_status(tp/fp) / fp_type / match_iou
    ground_truth 检测级属性：match_status(tp/fn) / match_iou
    保存视图：
        onnx_fp_<split>          有误检的图片
        onnx_fn_<split>          有漏检的图片
        onnx_errors_<split>      有误检或漏检的图片
        onnx_fp_only_<split>     只显示 FP 预测框（隐藏 TP）
        onnx_fn_only_<split>     只显示 FN 的 GT 框（预测框全部保留）
        onnx_errors_only_<split> 只显示 FP 预测框 + FN 的 GT 框

匹配规则
--------
- 只使用 score >= --conf 的预测。
- 同一张图内按 score 从高到低贪心匹配；同类别且 IoU >= --iou 记为 TP。
- 未匹配的预测记为 FP，并细分为：
    background        附近没有 GT
    class_confusion   和某个 GT 的 IoU >= --iou，但类别不同
    duplicate         同类别 GT 已被更高分预测匹配（重复框）
    localization      和 GT 有重叠（IoU >= --loc-iou）但不到 --iou（定位偏差）
- 未被任何预测匹配的 GT 记为 FN，并区分：
    small_object      GT 面积 < --small-area-px（默认 32*32=1024 px²）
    missed            其他漏检

用法
----
    conda activate fiftyone_env

    # 先包装预测
    python onnx_fp_fn/wrap_pred_coco.py

    # 默认 conf=0.25, IoU=0.5，输出 CSV 并启动 App
    python onnx_fp_fn/analyze_fp_fn.py

    # 不启动 App，只出 CSV
    python onnx_fp_fn/analyze_fp_fn.py --no-launch

    # 自定义阈值
    python onnx_fp_fn/analyze_fp_fn.py --conf 0.5 --iou 0.5 --split val

    # 端口冲突时
    python onnx_fp_fn/analyze_fp_fn.py --port 5152

注意
----
* 会在 deeppcb_yolo 数据集上新增字段和 predictions 字段（只针对指定 split）。
* 重复运行会覆盖同名字段、保存视图和 CSV。
* 低分预测不会写入 FiftyOne；换阈值请重新运行脚本。
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import fiftyone as fo
    from fiftyone import ViewField as F
except ImportError:
    print("[FATAL] 当前 Python 环境没有 fiftyone。")
    print("请先: conda activate fiftyone_env")
    raise SystemExit(2)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = "deeppcb_yolo"
DEFAULT_SPLIT = "val"
DEFAULT_PRED = HERE / "pred_val.json"
DEFAULT_GT_COCO = Path(
    r"D:\CV_FILE\my_FILE\CV_yolov8\datasets\Data_DeepPCB_YOLO\images\val_coco.json"
)
DEFAULT_OUTPUT_DIR = HERE / "output"

FP_TYPES = ("background", "class_confusion", "duplicate", "localization")
FN_CAUSES = ("small_object", "missed")


# ============================================================================
# 基础工具
# ============================================================================

def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def extract_predictions(data: Any) -> List[Dict[str, Any]]:
    """兼容裸列表和完整 COCO 字典。"""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        anns = data.get("annotations")
        if anns is None:
            anns = data.get("detections")
        if isinstance(anns, list):
            return anns
    raise ValueError("预测文件既不是 COCO result 列表，也没有 annotations/detections 字段")


def tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def ensure_field(ds, name: str, ftype) -> bool:
    if name in ds.get_field_schema(flat=True):
        return False
    ds.add_sample_field(name, ftype)
    return True


def image_maps(pred_data: Any, gt: Dict[str, Any]):
    """
    返回:
        id_to_name: {image_id: file_name}
        id_to_wh:   {image_id: (width, height)}
        cat_names:  {category_id: name}
    """
    if isinstance(pred_data, dict) and pred_data.get("images"):
        images = pred_data["images"]
    else:
        images = gt.get("images", [])

    id_to_name = {
        int(im["id"]): Path(str(im.get("file_name", ""))).name
        for im in images
        if "id" in im
    }
    id_to_wh = {
        int(im["id"]): (
            float(im.get("width") or 0.0),
            float(im.get("height") or 0.0),
        )
        for im in images
        if "id" in im
    }

    cats = (pred_data.get("categories") if isinstance(pred_data, dict) else None) \
        or gt.get("categories", [])
    cat_names = {
        int(c["id"]): str(c.get("name", c["id"]))
        for c in cats
        if "id" in c
    }
    return id_to_name, id_to_wh, cat_names


# ============================================================================
# 预测挂载
# ============================================================================

def attach_predictions(view, preds_by_file: Dict[str, List[Dict[str, Any]]],
                       cat_names: Dict[int, str], pred_field: str) -> int:
    attached = 0
    for sample in view.iter_samples(autosave=True):
        fname = Path(sample.filepath).name
        anns = preds_by_file.get(fname, [])
        iw = float(sample["image_width"] or 1.0)
        ih = float(sample["image_height"] or 1.0)

        dets = []
        for a in anns:
            try:
                x, y, w, h = (float(v) for v in a["bbox"])
                cid = int(a["category_id"])
            except Exception:
                continue
            if w <= 0 or h <= 0:
                continue
            label = cat_names.get(cid, f"class_{cid}")
            dets.append(fo.Detection(
                label=label,
                bounding_box=[x / iw, y / ih, w / iw, h / ih],
                confidence=float(a.get("score", 1.0)),
            ))

        sample[pred_field] = fo.Detections(detections=dets)
        attached += len(dets)
    return attached


# ============================================================================
# 匹配
# ============================================================================

def match_image(
    gt_dets,
    pred_dets,
    iw: float,
    ih: float,
    iou_thr: float,
    loc_iou: float,
    small_area_px: float,
) -> Dict[str, Any]:
    """
    返回:
        pred_results: 与 pred_dets 同序的列表，元素为
            {"status": "tp"/"fp", "fp_type": str|None, "match_iou": float}
        gt_results: 与 gt_dets 同序的列表，元素为
            {"status": "tp"/"fn", "match_iou": float, "fn_cause": str|None}
        counts: tp/fp/fn/tp_fp 等
    """
    gts = []
    for i, d in enumerate(gt_dets):
        bx, by, bw, bh = (float(v) for v in d.bounding_box)
        gts.append({
            "idx": i,
            "label": d.label,
            "box": (bx, by, bw, bh),
            "matched": False,
            "match_iou": 0.0,
        })

    preds = []
    for i, d in enumerate(pred_dets):
        bx, by, bw, bh = (float(v) for v in d.bounding_box)
        preds.append({
            "idx": i,
            "label": d.label,
            "box": (bx, by, bw, bh),
            "score": float(d.confidence or 0.0),
            "status": "fp",
            "fp_type": "background",
            "match_iou": 0.0,
        })

    gt_results = [
        {"status": "fn", "match_iou": 0.0, "fn_cause": "missed"} for _ in gts
    ]

    # 按 score 从高到低贪心匹配
    for p in sorted(preds, key=lambda z: -z["score"]):
        best = None
        best_iou = 0.0
        for g in gts:
            if g["matched"] or g["label"] != p["label"]:
                continue
            iou = iou_xywh(p["box"], g["box"])
            if iou > best_iou:
                best_iou, best = iou, g

        if best is not None and best_iou >= iou_thr:
            best["matched"] = True
            best["match_iou"] = best_iou
            gt_results[best["idx"]] = {
                "status": "tp", "match_iou": best_iou, "fn_cause": None,
            }
            p["status"] = "tp"
            p["fp_type"] = None
            p["match_iou"] = best_iou
            continue

        # FP 细分
        same_dup = 0.0
        diff_cls = 0.0
        any_overlap = 0.0
        for g in gts:
            iou = iou_xywh(p["box"], g["box"])
            if g["label"] == p["label"]:
                if g["matched"]:
                    same_dup = max(same_dup, iou)
            else:
                diff_cls = max(diff_cls, iou)
            any_overlap = max(any_overlap, iou)

        if same_dup >= iou_thr:
            p["fp_type"] = "duplicate"
        elif diff_cls >= iou_thr:
            p["fp_type"] = "class_confusion"
        elif any_overlap >= loc_iou:
            p["fp_type"] = "localization"
        else:
            p["fp_type"] = "background"
        p["match_iou"] = max(best_iou, same_dup, diff_cls, any_overlap)

    # 未匹配 GT = FN，区分小目标
    for g, r in zip(gts, gt_results):
        if r["status"] == "tp":
            continue
        _, _, bw, bh = g["box"]
        area_px = bw * iw * bh * ih
        r["fn_cause"] = "small_object" if area_px < small_area_px else "missed"

    tp = sum(1 for r in preds if r["status"] == "tp")
    fp = sum(1 for r in preds if r["status"] == "fp")
    fn = sum(1 for r in gt_results if r["status"] == "fn")

    return {
        "pred_results": preds,
        "gt_results": gt_results,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_count": len(gts),
        "pred_count": len(preds),
    }


# ============================================================================
# CSV 输出
# ============================================================================

def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_outputs(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    records: 每张图一条，含 image_id/image/counts/pred_results/gt_results/...
    返回 per_image / per_class / per_detection 三个行列表。
    """
    per_image: List[Dict[str, Any]] = []
    per_detection: List[Dict[str, Any]] = []
    class_acc: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "gt_count": 0, "pred_count": 0, "tp": 0, "fp": 0, "fn": 0,
        "fp_background": 0, "fp_class_confusion": 0,
        "fp_duplicate": 0, "fp_localization": 0,
        "fn_small_object": 0, "fn_missed": 0,
    })

    for rec in records:
        split = rec["split"]
        image = rec["image"]
        image_id = rec["image_id"]
        preds = rec["pred_results"]
        gts = rec["gt_results"]

        fp_types = Counter(p["fp_type"] for p in preds if p["status"] == "fp")
        fn_causes = Counter(g["fn_cause"] for g in gts if g["status"] == "fn")
        scores = [p["score"] for p in preds]

        per_image.append({
            "split": split,
            "image_id": image_id,
            "image": image,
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

        # 预测明细
        for p, r in zip(preds, rec["pred_results"]):
            per_detection.append({
                "split": split,
                "image_id": image_id,
                "image": image,
                "status": "TP" if r["status"] == "tp" else "FP",
                "class_name": p["label"],
                "score": round(p["score"], 6),
                "x": round(p["box"][0] * rec["iw"], 2),
                "y": round(p["box"][1] * rec["ih"], 2),
                "w": round(p["box"][2] * rec["iw"], 2),
                "h": round(p["box"][3] * rec["ih"], 2),
                "area_px": round(p["box"][2] * rec["iw"] * p["box"][3] * rec["ih"], 2),
                "match_iou": round(r["match_iou"], 6),
                "detail": r["fp_type"] or "",
            })
            acc = class_acc[p["label"]]
            acc["pred_count"] += 1
            if r["status"] == "tp":
                acc["tp"] += 1
            else:
                acc["fp"] += 1
                acc[f"fp_{r['fp_type']}"] += 1

        # 漏检明细
        for g, r in zip(rec["gt_dets"], rec["gt_results"]):
            if r["status"] != "fn":
                continue
            bx, by, bw, bh = (float(v) for v in g.bounding_box)
            per_detection.append({
                "split": split,
                "image_id": image_id,
                "image": image,
                "status": "FN",
                "class_name": g.label,
                "score": "",
                "x": round(bx * rec["iw"], 2),
                "y": round(by * rec["ih"], 2),
                "w": round(bw * rec["iw"], 2),
                "h": round(bh * rec["ih"], 2),
                "area_px": round(bw * rec["iw"] * bh * rec["ih"], 2),
                "match_iou": round(r["match_iou"], 6),
                "detail": r["fn_cause"] or "",
            })
            acc = class_acc[g.label]
            acc["gt_count"] += 1
            acc["fn"] += 1
            acc[f"fn_{r['fn_cause']}"] += 1

    # FN 的 GT 已在上面的分支累加；这里补上 TP 的 GT
    for rec in records:
        for g, r in zip(rec["gt_dets"], rec["gt_results"]):
            if r["status"] == "tp":
                class_acc[g.label]["gt_count"] += 1

    per_class: List[Dict[str, Any]] = []
    for label in sorted(class_acc):
        acc = class_acc[label]
        per_class.append({
            "split": records[0]["split"] if records else "",
            "class_name": label,
            "gt_count": acc["gt_count"],
            "pred_count": acc["pred_count"],
            "tp": acc["tp"],
            "fp": acc["fp"],
            "fn": acc["fn"],
            "precision": round(safe_div(acc["tp"], acc["tp"] + acc["fp"]), 6),
            "recall": round(safe_div(acc["tp"], acc["tp"] + acc["fn"]), 6),
            "f1": round(safe_div(2 * acc["tp"],
                                2 * acc["tp"] + acc["fp"] + acc["fn"]), 6),
            "fp_background": acc["fp_background"],
            "fp_class_confusion": acc["fp_class_confusion"],
            "fp_duplicate": acc["fp_duplicate"],
            "fp_localization": acc["fp_localization"],
            "fn_small_object": acc["fn_small_object"],
            "fn_missed": acc["fn_missed"],
        })

    return {
        "per_image": per_image,
        "per_class": per_class,
        "per_detection": per_detection,
    }


# ============================================================================
# 写回 FiftyOne
# ============================================================================

def ensure_analysis_fields(ds, pred_field: str) -> None:
    for name in ("tp_count", "fp_count", "fn_count", "pred_count", "gt_count"):
        ensure_field(ds, name, fo.IntField)
    for name in ("precision", "recall"):
        ensure_field(ds, name, fo.FloatField)

    pred_base = f"{pred_field}.detections"
    ensure_field(ds, f"{pred_base}.match_status", fo.StringField)
    ensure_field(ds, f"{pred_base}.fp_type", fo.StringField)
    ensure_field(ds, f"{pred_base}.match_iou", fo.FloatField)

    ensure_field(ds, "ground_truth.detections.match_status", fo.StringField)
    ensure_field(ds, "ground_truth.detections.match_iou", fo.FloatField)


def write_back(view, records: List[Dict[str, Any]], pred_field: str) -> None:
    by_name = {rec["image"]: rec for rec in records}
    for sample in view.iter_samples(autosave=True):
        rec = by_name.get(Path(sample.filepath).name)
        if rec is None:
            continue

        pred_dets = sample[pred_field].detections if sample[pred_field] else []
        gt_dets = sample.ground_truth.detections if sample.ground_truth else []

        for det, r in zip(pred_dets, rec["pred_results"]):
            det["match_status"] = r["status"]
            det["fp_type"] = r["fp_type"]
            det["match_iou"] = float(r["match_iou"])

        for det, r in zip(gt_dets, rec["gt_results"]):
            det["match_status"] = r["status"]
            det["match_iou"] = float(r["match_iou"])

        sample["tp_count"] = rec["tp"]
        sample["fp_count"] = rec["fp"]
        sample["fn_count"] = rec["fn"]
        sample["pred_count"] = rec["pred_count"]
        sample["gt_count"] = rec["gt_count"]
        sample["precision"] = safe_div(rec["tp"], rec["tp"] + rec["fp"])
        sample["recall"] = safe_div(rec["tp"], rec["tp"] + rec["fn"])


def save_views(ds, split: str, conf: float, iou: float,
               pred_field: str = "predictions") -> None:
    base = ds.match(F("split") == split)
    desc = f"{split}: conf>={conf:g}, IoU>={iou:g}"
    fp_view = base.match(F("fp_count") > 0)
    fn_view = base.match(F("fn_count") > 0)
    err_view = base.match((F("fp_count") > 0) | (F("fn_count") > 0))

    ds.save_view(f"onnx_fp_{split}", fp_view,
                 description=f"有误检的图片（{desc}）", overwrite=True)
    ds.save_view(f"onnx_fn_{split}", fn_view,
                 description=f"有漏检的图片（{desc}）", overwrite=True)
    ds.save_view(f"onnx_errors_{split}", err_view,
                 description=f"有误检或漏检的图片（{desc}）", overwrite=True)

    # 只显示 FP 预测框（隐藏 TP），便于逐图确认误检
    ds.save_view(
        f"onnx_fp_only_{split}",
        fp_view.filter_labels(
            pred_field, F("match_status") == "fp", only_matches=False
        ),
        description=f"只显示误检预测框（{desc}）",
        overwrite=True,
    )
    # 只显示 FN 的 GT 框（隐藏已匹配 GT），预测框全部保留
    ds.save_view(
        f"onnx_fn_only_{split}",
        fn_view.filter_labels(
            "ground_truth", F("match_status") == "fn", only_matches=False
        ),
        description=f"只显示漏检 GT 框（{desc}）",
        overwrite=True,
    )
    # 错误总览：只显示 FP 预测框 + FN 的 GT 框
    ds.save_view(
        f"onnx_errors_only_{split}",
        err_view.filter_labels(
            pred_field, F("match_status") == "fp", only_matches=False
        ).filter_labels(
            "ground_truth", F("match_status") == "fn", only_matches=False
        ),
        description=f"只显示误检框和漏检 GT 框（{desc}）",
        overwrite=True,
    )


# ============================================================================
# 打印与启动
# ============================================================================

def print_summary(per_class, per_image, fp_types, fn_causes) -> None:
    tp = sum(r["tp"] for r in per_image)
    fp = sum(r["fp"] for r in per_image)
    fn = sum(r["fn"] for r in per_image)
    print("\n--- 总体（当前阈值）---")
    print(f"TP={tp}  FP={fp}  FN={fn}")
    print(f"Precision={safe_div(tp, tp + fp):.4f}  "
          f"Recall={safe_div(tp, tp + fn):.4f}  "
          f"F1={safe_div(2 * tp, 2 * tp + fp + fn):.4f}")

    print("\n--- 误检类型 ---")
    for k in FP_TYPES:
        print(f"  {k:16s}: {fp_types.get(k, 0)}")

    print("\n--- 漏检原因 ---")
    for k in FN_CAUSES:
        print(f"  {k:16s}: {fn_causes.get(k, 0)}")

    print("\n--- 逐类指标 ---")
    print(f"{'class':12s}{'GT':>6}{'Pred':>6}{'TP':>6}{'FP':>6}{'FN':>6}"
          f"{'P':>8}{'R':>8}{'F1':>8}")
    for r in per_class:
        print(f"{r['class_name']:12s}{r['gt_count']:>6}{r['pred_count']:>6}"
              f"{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}"
              f"{r['precision']:>8.3f}{r['recall']:>8.3f}{r['f1']:>8.3f}")

    print("\n--- 误检最多的图（前 10）---")
    for r in sorted(per_image, key=lambda z: (-z["fp"], -z["fn"]))[:10]:
        if r["fp"] == 0:
            break
        print(f"  {r['image']}: FP={r['fp']} FN={r['fn']} "
              f"P={r['precision']:.3f} R={r['recall']:.3f}")

    print("\n--- 漏检最多的图（前 10）---")
    for r in sorted(per_image, key=lambda z: (-z["fn"], -z["fp"]))[:10]:
        if r["fn"] == 0:
            break
        print(f"  {r['image']}: FN={r['fn']} FP={r['fp']} "
              f"P={r['precision']:.3f} R={r['recall']:.3f}")


def launch_app(view, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            print(f"\n[ERROR] 端口 {port} 已被占用。")
            print(f"  用 --port {port + 1} 重跑，或强制结束旧 App 进程。")
            return

    print(f"\n[App] http://localhost:{port}")
    print("[App] 左侧 Saved views 选 onnx_fp_<split> / onnx_fn_<split>；")
    print("[App] 或 Filters 侧栏用 fp_count / fn_count 筛选。")
    session = fo.launch_app(view, port=port, auto=True)
    try:
        session.wait()
    except KeyboardInterrupt:
        print("\n[App] 已退出")


# ============================================================================
# CLI
# ============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="逐图/逐类误检漏检分析，并写回 FiftyOne 可视化",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python onnx_fp_fn/analyze_fp_fn.py
  python onnx_fp_fn/analyze_fp_fn.py --no-launch
  python onnx_fp_fn/analyze_fp_fn.py --conf 0.5 --iou 0.5 --split val
  python onnx_fp_fn/analyze_fp_fn.py --port 5152
        """,
    )
    p.add_argument("--dataset", default=DEFAULT_DATASET,
                   help=f"FiftyOne 数据集名，默认 {DEFAULT_DATASET}")
    p.add_argument("--split", default=DEFAULT_SPLIT,
                   help=f"要分析的 split，默认 {DEFAULT_SPLIT}")
    p.add_argument("--pred", type=Path, default=DEFAULT_PRED,
                   help=f"预测 JSON，默认 {DEFAULT_PRED}")
    p.add_argument("--gt-coco", type=Path, default=DEFAULT_GT_COCO,
                   help=f"GT COCO JSON，默认 {DEFAULT_GT_COCO}")
    p.add_argument("--pred-field", default="predictions",
                   help="写入 FiftyOne 的预测字段名，默认 predictions")
    p.add_argument("--conf", type=float, default=0.25,
                   help="参与分析的置信度阈值，默认 0.25")
    p.add_argument("--iou", type=float, default=0.5,
                   help="判定 TP 的 IoU 阈值，默认 0.5")
    p.add_argument("--loc-iou", type=float, default=0.1,
                   help="定位偏差 FP 的最小重叠 IoU，默认 0.1")
    p.add_argument("--small-area-px", type=float, default=1024.0,
                   help="FN 小目标面积阈值（像素面积），默认 1024 (32²)")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                   help=f"CSV 输出目录，默认 {DEFAULT_OUTPUT_DIR}")
    p.add_argument("--no-launch", action="store_true",
                   help="只写 CSV/FiftyOne 字段，不启动 App")
    p.add_argument("--port", type=int, default=5151,
                   help="FiftyOne App 端口，默认 5151")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.pred.is_file():
        print(f"[FATAL] 预测文件不存在: {args.pred}")
        print("请先运行: python onnx_fp_fn/wrap_pred_coco.py")
        return 2
    if not args.gt_coco.is_file():
        print(f"[FATAL] GT COCO 不存在: {args.gt_coco}")
        return 2
    if args.dataset not in fo.list_datasets():
        print(f"[FATAL] FiftyOne 数据集不存在: {args.dataset}")
        print("请先运行 check_dataset.py 构建数据集。")
        return 2

    ds = fo.load_dataset(args.dataset)
    view = ds.match(F("split") == args.split)
    if len(view) == 0:
        print(f"[FATAL] split={args.split!r} 没有样本")
        return 2

    gt = load_json(args.gt_coco)
    pred_data = load_json(args.pred)
    try:
        preds = extract_predictions(pred_data)
    except ValueError as exc:
        print(f"[FATAL] {exc}")
        return 2

    id_to_name, id_to_wh, cat_names = image_maps(pred_data, gt)

    # 按文件名分组，并过滤置信度
    by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    below = unknown = bad = 0
    for a in preds:
        try:
            score = float(a.get("score", 0.0))
            iid = int(a["image_id"])
            int(a["category_id"])
            bbox = a["bbox"]
            if len(bbox) != 4:
                raise ValueError
        except Exception:
            bad += 1
            continue
        if score < args.conf:
            below += 1
            continue
        fname = id_to_name.get(iid)
        if not fname:
            unknown += 1
            continue
        by_file[fname].append(a)

    print(f"[预测] 原始 {len(preds)} 条；conf>={args.conf:g} 保留 "
          f"{sum(len(v) for v in by_file.values())} 条；"
          f"低于阈值 {below}，未知 image_id {unknown}，非法 {bad}")

    # 1) 挂载预测
    n_pred = attach_predictions(view, by_file, cat_names, args.pred_field)
    print(f"[FiftyOne] 已写入 {args.pred_field} 字段：{n_pred} 个预测框")

    # 2) 新增分析字段
    ensure_analysis_fields(ds, args.pred_field)

    # 3) 匹配 + 统计
    records: List[Dict[str, Any]] = []
    fp_types: Counter = Counter()
    fn_causes: Counter = Counter()

    for sample in view.iter_samples(autosave=True):
        fname = Path(sample.filepath).name
        pred_dets = sample[args.pred_field].detections if sample[args.pred_field] else []
        gt_dets = sample.ground_truth.detections if sample.ground_truth else []
        iw = float(sample["image_width"] or 1.0)
        ih = float(sample["image_height"] or 1.0)

        res = match_image(
            gt_dets, pred_dets, iw, ih,
            iou_thr=args.iou, loc_iou=args.loc_iou,
            small_area_px=args.small_area_px,
        )

        image_id = None
        for iid, name in id_to_name.items():
            if name == fname:
                image_id = iid
                break

        records.append({
            "split": args.split,
            "image_id": image_id if image_id is not None else "",
            "image": fname,
            "iw": iw,
            "ih": ih,
            "gt_dets": gt_dets,
            "pred_results": res["pred_results"],
            "gt_results": res["gt_results"],
            "tp": res["tp"],
            "fp": res["fp"],
            "fn": res["fn"],
            "gt_count": res["gt_count"],
            "pred_count": res["pred_count"],
        })

        for r in res["pred_results"]:
            if r["status"] == "fp":
                fp_types[r["fp_type"]] += 1
        for r in res["gt_results"]:
            if r["status"] == "fn":
                fn_causes[r["fn_cause"]] += 1

    # 4) 写回 FiftyOne
    write_back(view, records, args.pred_field)
    save_views(ds, args.split, args.conf, args.iou, args.pred_field)

    # 5) CSV
    outputs = build_outputs(records)
    suffix = f"{args.split}_conf{tag(args.conf)}_iou{tag(args.iou)}"
    out_dir = args.output_dir
    per_image_path = out_dir / f"per_image_fp_fn_{suffix}.csv"
    per_class_path = out_dir / f"per_class_fp_fn_{suffix}.csv"
    per_det_path = out_dir / f"per_detection_fp_fn_{suffix}.csv"

    write_csv(per_image_path, outputs["per_image"], [
        "split", "image_id", "image", "gt_count", "pred_count",
        "tp", "fp", "fn", "precision", "recall",
        "fp_background", "fp_class_confusion", "fp_duplicate", "fp_localization",
        "fn_small_object", "fn_missed", "score_min", "score_max",
    ])
    write_csv(per_class_path, outputs["per_class"], [
        "split", "class_name", "gt_count", "pred_count", "tp", "fp", "fn",
        "precision", "recall", "f1",
        "fp_background", "fp_class_confusion", "fp_duplicate", "fp_localization",
        "fn_small_object", "fn_missed",
    ])
    write_csv(per_det_path, outputs["per_detection"], [
        "split", "image_id", "image", "status", "class_name", "score",
        "x", "y", "w", "h", "area_px", "match_iou", "detail",
    ])

    print_summary(outputs["per_class"], outputs["per_image"], fp_types, fn_causes)

    print("\n--- 输出文件 ---")
    print(f"  逐图 : {per_image_path}")
    print(f"  逐类 : {per_class_path}")
    print(f"  明细 : {per_det_path}")
    print(f"\n[FiftyOne] 已保存视图:")
    for prefix in ("fp", "fn", "errors", "fp_only", "fn_only", "errors_only"):
        print(f"  onnx_{prefix}_{args.split}")

    if not args.no_launch:
        launch_app(view, args.port)
    else:
        print("\n[提示] 已跳过启动 App。手动启动：")
        print(f"  python -c \"import fiftyone as fo; "
              f"fo.launch_app(fo.load_dataset('{args.dataset}'), port={args.port})\"")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
