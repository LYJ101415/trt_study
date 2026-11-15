#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
分割 / 姿态后处理与 OKS 的合成数据自测（不需要真实 ONNX 模型）。

运行：
    D:\\anaconda_1\\envs\\fiftyone_env\\python.exe test_seg_pose_postprocess.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from coco_task_common import (  # noqa: E402
    LetterboxMeta,
    build_match_records,
    configure_stdio,
    mask_to_polygons,
    match_objects,
    oks,
    polygons_to_rle,
    resolve_category_ids,
    rle_iou,
    summarize_match,
    write_match_csvs,
)
from pycocotools_test_seg import postprocess_seg  # noqa: E402
from pycocotools_test_pose import postprocess_pose  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def meta_640() -> LetterboxMeta:
    return LetterboxMeta(
        r=1.0, left=0, top=0, w0=640, h0=640,
        new_w=640, new_h=640, input_w=640, input_h=640,
    )


def test_category_mapping() -> None:
    fake = SimpleNamespace(dataset={"categories": [{"id": 1}, {"id": 3}]})
    ids = resolve_category_ids(fake, 2)
    check(ids == [1, 3], f"category mapping 错误: {ids}")
    ids = resolve_category_ids(fake, 2, explicit=[5, 7])
    check(ids == [5, 7], "显式 category mapping 错误")
    try:
        resolve_category_ids(fake, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("类别数不匹配时应报错")


def test_mask_and_rle() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:60, 30:70] = 1
    polygons = mask_to_polygons(mask, min_area=1.0)
    check(len(polygons) == 1, f"polygon 数量错误: {len(polygons)}")
    rle = polygons_to_rle(polygons, 100, 100)
    check(abs(float(rle_iou(rle, rle)) - 1.0) < 1e-6, "RLE 自 IoU 应为 1")
    from pycocotools import mask as mask_utils
    area = float(mask_utils.area(rle))
    check(1400.0 < area < 1700.0, f"RLE 面积错误: {area}")


def test_oks() -> None:
    sigmas = np.array([0.05], dtype=np.float64)
    gt = [100.0, 100.0, 2.0]
    check(abs(oks(gt, gt, 10000.0, sigmas) - 1.0) < 1e-9, "OKS 完全重合应为 1")
    shifted = [110.0, 100.0, 2.0]
    expected = float(np.exp(-0.5))
    value = oks(shifted, gt, 10000.0, sigmas)
    check(abs(value - expected) < 1e-6, f"OKS 偏移 10px 错误: {value} vs {expected}")
    invisible = [100.0, 100.0, 0.0]
    check(oks(gt, invisible, 10000.0, sigmas) == 0.0, "无可见点 OKS 应为 0")


def test_postprocess_pose() -> None:
    k = 17
    pred = np.zeros((1, 4 + 1 + 3 * k, 8400), dtype=np.float32)
    pred[0, 0, 0] = 320.0
    pred[0, 1, 0] = 320.0
    pred[0, 2, 0] = 100.0
    pred[0, 3, 0] = 100.0
    pred[0, 4, 0] = 0.9
    for kp in range(k):
        pred[0, 5 + 3 * kp, 0] = 300.0 + kp
        pred[0, 5 + 3 * kp + 1, 0] = 310.0 + kp
        pred[0, 5 + 3 * kp + 2, 0] = 0.9

    dets, k_model = postprocess_pose(
        pred, meta_640(), num_classes=1, category_ids=[1],
        cat_names={1: "person"}, conf_thres=0.25, nms_iou=0.7,
        max_det=300, kpt_conf=0.25, num_keypoints=k,
    )
    check(k_model == k, "关键点数解析错误")
    check(len(dets) == 1, f"pose 检测数错误: {len(dets)}")
    det = dets[0]
    check(len(det["keypoints"]) == 3 * k, "keypoints 长度错误")
    check(det["num_keypoints"] == k, "num_keypoints 错误")
    check(abs(det["bbox"][0] - 270.0) < 1e-3, f"bbox x 错误: {det['bbox']}")
    check(abs(det["bbox"][1] - 270.0) < 1e-3, f"bbox y 错误: {det['bbox']}")
    check(abs(det["bbox"][2] - 100.0) < 1e-3, f"bbox w 错误: {det['bbox']}")
    check(abs(det["keypoints"][0] - 300.0) < 1e-3, "关键点 x 未正确还原")


def test_postprocess_seg() -> None:
    nc = 1
    pred = np.zeros((1, 4 + nc + 32, 8400), dtype=np.float32)
    pred[0, 0, 0] = 320.0
    pred[0, 1, 0] = 320.0
    pred[0, 2, 0] = 200.0
    pred[0, 3, 0] = 200.0
    pred[0, 4, 0] = 0.9
    pred[0, 5, 0] = 10.0  # 第一个 mask 系数

    proto = np.zeros((1, 32, 160, 160), dtype=np.float32)
    proto[0, 0, 40:120, 40:120] = 10.0

    dets = postprocess_seg(
        pred, proto, meta_640(), num_classes=nc, category_ids=[1],
        cat_names={1: "object"}, conf_thres=0.25, nms_iou=0.7,
        max_det=300, mask_thres=0.5, min_mask_area=4.0,
        crop_mask_bbox=True,
    )
    check(len(dets) == 1, f"seg 检测数错误: {len(dets)}")
    det = dets[0]
    check(len(det["segmentation"]) >= 1, "segmentation 为空")
    check(det["area"] > 1000, f"mask 面积异常: {det['area']}")
    # proto 的 40:120 -> 原图 160:480，再被检测框 220:420 裁剪。
    check(200.0 <= det["bbox"][0] <= 240.0, f"seg bbox x 异常: {det['bbox']}")
    check(180.0 <= det["bbox"][2] <= 220.0, f"seg bbox w 异常: {det['bbox']}")


def test_matching_and_csv() -> None:
    def iou_fn(p, g):
        return float(p.get("iou", 0.0))

    gts = [{"label": 1, "area": 100.0, "name": "a", "x": 0, "y": 0, "w": 10, "h": 10}]
    preds = [
        {"label": 1, "score": 0.9, "area": 100.0, "name": "a", "iou": 1.0,
         "x": 0, "y": 0, "w": 10, "h": 10},
        {"label": 1, "score": 0.8, "area": 100.0, "name": "a", "iou": 1.0,
         "x": 0, "y": 0, "w": 10, "h": 10},
    ]
    m = match_objects(preds, gts, iou_fn, iou_thr=0.5, loc_iou=0.1,
                      small_area_px=50.0)
    check(m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 0, f"匹配计数错误: {m}")
    check(m["pred_results"][1]["fp_type"] == "duplicate",
          f"重复 FP 类型错误: {m['pred_results'][1]}")

    m2 = match_objects(
        [{"label": 2, "score": 0.9, "area": 100.0, "name": "b", "iou": 1.0,
          "x": 0, "y": 0, "w": 10, "h": 10}],
        gts, iou_fn, iou_thr=0.5, loc_iou=0.1, small_area_px=50.0,
    )
    check(m2["pred_results"][0]["fp_type"] == "class_confusion", "类别混淆未识别")
    check(m2["gt_results"][0]["fn_cause"] == "missed", "FN 类型错误")

    m3 = match_objects(
        [], [{"label": 1, "area": 10.0, "name": "a",
              "x": 0, "y": 0, "w": 3, "h": 3}],
        iou_fn, iou_thr=0.5, loc_iou=0.1, small_area_px=50.0,
    )
    check(m3["gt_results"][0]["fn_cause"] == "small_object", "小目标 FN 未识别")

    rec = build_match_records(m, preds, gts, image="x.jpg", image_id=1)
    summary = summarize_match([rec])
    check(summary["tp"] == 1 and summary["fp"] == 1, "汇总计数错误")
    with tempfile.TemporaryDirectory() as td:
        paths = write_match_csvs(
            [rec], Path(td), prefix="seg", split="val",
            config_tag="conf0.25_iou0.5", cat_names={1: "a"},
        )
        for p in paths.values():
            check(p.is_file() and p.stat().st_size > 0, f"CSV 未生成: {p}")


def main() -> int:
    configure_stdio()
    tests = [
        test_category_mapping,
        test_mask_and_rle,
        test_oks,
        test_postprocess_pose,
        test_postprocess_seg,
        test_matching_and_csv,
    ]
    for t in tests:
        t()
        print(f"[OK] {t.__name__}")
    print(f"\n全部 {len(tests)} 项自测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
