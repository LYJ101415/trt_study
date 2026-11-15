#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
COCO instances / person_keypoints -> YOLO segment / pose 标签 + 数据集 YAML
=========================================================================

目的
----
`data_check` 的原始数据分析读取的是 **YOLO 标签文件**，不是 COCO JSON。
mini_coco 只有 COCO JSON，所以要先做一次格式转换：

- `instances_*.json`        -> `segment` 标签：`class x1 y1 x2 y2 ...`
- `person_keypoints_*.json` -> `pose` 标签：`class cx cy w h x1 y1 v1 ...`

本脚本**只新增文件**，不修改原项目代码，也不复制图片：

```text
<out-root>/
├── labels/
│   └── val2017/          # 与图片目录同名，data_check 会自动找到
│       ├── 000000000139.txt
│       └── ...
└── mini_coco_segment.yaml
```

YAML 里的 `val` 直接指向原始图片目录，因此不需要复制 5000 张图。

用法
----
segment::

    python data_check/coco_to_yolo.py ^
      --task segment ^
      --ann D:\\CV_FILE\\datasets\\mini_coco\\annotations_coco\\instances_val2017.json ^
      --images D:\\CV_FILE\\datasets\\mini_coco\\val2017 ^
      --out-root D:\\CV_FILE\\CV_work\\data\\mini_coco_seg

pose::

    python data_check/coco_to_yolo.py ^
      --task pose ^
      --ann D:\\CV_FILE\\datasets\\mini_coco\\annotations_coco\\person_keypoints_val2017.json ^
      --images D:\\CV_FILE\\datasets\\mini_coco\\val2017 ^
      --out-root D:\\CV_FILE\\CV_work\\data\\mini_coco_pose

转换完成后运行::

    python data_check/main.py --task segment ^
      --dataset-yaml D:\\CV_FILE\\CV_work\\data\\mini_coco_seg\\mini_coco_segment.yaml ^
      --dataset-name mini_coco_segment_datacheck --split val --no-launch

    python data_check/main.py --task pose ^
      --dataset-yaml D:\\CV_FILE\\CV_work\\data\\mini_coco_pose\\mini_coco_pose.yaml ^
      --dataset-name mini_coco_pose_datacheck --split val --no-launch
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _configure_stdio() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _polygon_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    s = 0.0
    for i in range(len(points)):
        x1, y1 = float(points[i][0]), float(points[i][1])
        x2, y2 = float(points[(i + 1) % len(points)][0]), float(points[(i + 1) % len(points)][1])
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _largest_polygon_from_rle(
    seg: Dict[str, Any],
    h: int,
    w: int,
) -> Optional[List[List[float]]]:
    """COCO RLE -> 最大外轮廓 polygon（原图像素坐标）。"""
    try:
        if isinstance(seg.get("counts"), list):
            rle = mask_utils.frPyObjects(seg, h, w)
        else:
            rle = seg
        mask = mask_utils.decode(rle)
    except Exception:
        return None
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 1.0:
        return None
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, max(0.5, 0.001 * peri), True).reshape(-1, 2)
    if len(approx) < 3:
        return None
    return [[float(x), float(y)] for x, y in approx]


def _segment_polygon(
    ann: Dict[str, Any],
    h: int,
    w: int,
    include_crowd: bool,
) -> Optional[List[List[float]]]:
    """从 COCO annotation 取一个最大 polygon；polygon list / RLE 都支持。"""
    if int(ann.get("iscrowd", 0)) and not include_crowd:
        return None
    seg = ann.get("segmentation")
    if not seg:
        return None

    if isinstance(seg, list):
        polygons = []
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
                pts = [[float(poly[i]), float(poly[i + 1])] for i in range(0, len(poly), 2)]
                if len(pts) >= 3 and _polygon_area(pts) > 0:
                    polygons.append(pts)
        if not polygons:
            return None
        return max(polygons, key=_polygon_area)

    if isinstance(seg, dict):
        return _largest_polygon_from_rle(seg, h, w)
    return None


# ---------------------------------------------------------------------------
# 转换
# ---------------------------------------------------------------------------

def _category_mapping(
    coco: COCO,
    explicit_ids: Optional[Sequence[int]],
) -> Tuple[List[int], List[str], Dict[int, int]]:
    cats = sorted(coco.dataset.get("categories", []), key=lambda c: int(c["id"]))
    cat_ids = [int(c["id"]) for c in cats]
    names = [str(c.get("name", c["id"])) for c in cats]
    if explicit_ids is not None:
        cat_ids = [int(v) for v in explicit_ids]
        names = [str(coco.coco_cat_id_to_name.get(cid, cid)) if hasattr(coco, "coco_cat_id_to_name") else str(cid) for cid in cat_ids]
    mapping = {cid: i for i, cid in enumerate(cat_ids)}
    return cat_ids, names, mapping


def convert_segment(
    coco: COCO,
    images_dir: Path,
    out_root: Path,
    include_crowd: bool,
) -> Dict[str, Any]:
    cat_ids, names, mapping = _category_mapping(coco, None)
    labels_dir = out_root / "labels" / images_dir.name
    labels_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    for img_id in sorted(int(i) for i in coco.getImgIds()):
        img = coco.loadImgs(img_id)[0]
        h, w = int(img["height"]), int(img["width"])
        lines: List[str] = []
        for ann in coco.imgToAnns.get(img_id, []):
            cid = int(ann["category_id"])
            if cid not in mapping:
                stats["unknown_category"] += 1
                continue
            poly = _segment_polygon(ann, h, w, include_crowd)
            if poly is None:
                stats["skipped_crowd_or_bad_seg"] += 1
                continue
            coords: List[str] = []
            for x, y in poly:
                coords.extend([f"{_clip01(x / max(w, 1)):.6f}", f"{_clip01(y / max(h, 1)):.6f}"])
            if len(coords) < 6:
                stats["skipped_too_few_points"] += 1
                continue
            lines.append(f"{mapping[cid]} " + " ".join(coords))
            stats["objects"] += 1

        label_path = labels_dir / f"{Path(img['file_name']).stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")
        stats["images"] += 1

    yaml_path = out_root / "mini_coco_segment.yaml"
    _write_yaml(
        yaml_path, out_root, images_dir,
        nc=len(names), names=names, kpt_shape=None,
    )
    stats["label_dir"] = str(labels_dir)
    stats["yaml"] = str(yaml_path)
    stats["classes"] = len(names)
    return dict(stats)


def convert_pose(
    coco: COCO,
    images_dir: Path,
    out_root: Path,
    skip_zero_keypoints: bool,
) -> Dict[str, Any]:
    cat_ids, names, mapping = _category_mapping(coco, None)
    labels_dir = out_root / "labels" / images_dir.name
    labels_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    for img_id in sorted(int(i) for i in coco.getImgIds()):
        img = coco.loadImgs(img_id)[0]
        h, w = int(img["height"]), int(img["width"])
        lines: List[str] = []
        for ann in coco.imgToAnns.get(img_id, []):
            cid = int(ann["category_id"])
            if cid not in mapping:
                stats["unknown_category"] += 1
                continue
            kps = ann.get("keypoints") or []
            if len(kps) % 3 != 0 or len(kps) < 3:
                stats["bad_keypoints"] += 1
                continue
            num_kpts = len(kps) // 3
            num_visible = sum(1 for i in range(num_kpts) if float(kps[i * 3 + 2]) > 0)
            if skip_zero_keypoints and num_visible == 0:
                stats["skipped_zero_keypoints"] += 1
                continue

            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                stats["bad_bbox"] += 1
                continue
            x, y, bw, bh = [float(v) for v in bbox]
            if bw <= 0 or bh <= 0:
                stats["bad_bbox"] += 1
                continue
            cx = _clip01((x + bw / 2.0) / max(w, 1))
            cy = _clip01((y + bh / 2.0) / max(h, 1))
            nw = min(1.0, bw / max(w, 1))
            nh = min(1.0, bh / max(h, 1))

            parts = [str(mapping[cid]), f"{cx:.6f}", f"{cy:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
            for i in range(num_kpts):
                kx, ky, kv = float(kps[i * 3]), float(kps[i * 3 + 1]), float(kps[i * 3 + 2])
                if kv <= 0:
                    # data_check 会把 v=0 当成 NaN，OKS 会跳过
                    parts.extend(["0.000000", "0.000000", "0"])
                else:
                    parts.extend([
                        f"{_clip01(kx / max(w, 1)):.6f}",
                        f"{_clip01(ky / max(h, 1)):.6f}",
                        str(int(kv)),
                    ])
            lines.append(" ".join(parts))
            stats["objects"] += 1
            stats["visible_keypoints"] += num_visible
            if num_visible == 0:
                stats["zero_keypoint_objects"] += 1

        label_path = labels_dir / f"{Path(img['file_name']).stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")
        stats["images"] += 1

    yaml_path = out_root / "mini_coco_pose.yaml"
    _write_yaml(
        yaml_path, out_root, images_dir,
        nc=len(names), names=names, kpt_shape=[17, 3],
    )
    stats["label_dir"] = str(labels_dir)
    stats["yaml"] = str(yaml_path)
    stats["classes"] = len(names)
    return dict(stats)


def _write_yaml(
    yaml_path: Path,
    out_root: Path,
    images_dir: Path,
    nc: int,
    names: Sequence[str],
    kpt_shape: Optional[Sequence[int]],
) -> None:
    data: Dict[str, Any] = {
        "path": str(out_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": str(images_dir.resolve()).replace("\\", "/"),
        "nc": int(nc),
        "names": list(names),
    }
    if kpt_shape is not None:
        data["kpt_shape"] = list(kpt_shape)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="COCO instances/person_keypoints -> YOLO segment/pose labels + YAML",
    )
    p.add_argument("--task", required=True, choices=["segment", "pose"])
    p.add_argument("--ann", required=True, help="COCO annotation JSON")
    p.add_argument("--images", required=True, help="原始图片目录，例如 .../val2017")
    p.add_argument("--out-root", required=True, help="输出根目录")
    p.add_argument("--include-crowd", action="store_true",
                   help="segment: 把 crowd RLE 也转成最大外轮廓（默认跳过）")
    p.add_argument("--skip-zero-keypoints", action="store_true",
                   help="pose: 跳过 num_keypoints=0 的标注（默认保留）")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    args = parse_args(argv)

    ann_path = Path(args.ann)
    images_dir = Path(args.images)
    out_root = Path(args.out_root)
    if not ann_path.is_file():
        print(f"[ERROR] annotation 不存在: {ann_path}")
        return 2
    if not images_dir.is_dir():
        print(f"[ERROR] 图片目录不存在: {images_dir}")
        return 2
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"COCO -> YOLO {args.task}")
    print("=" * 72)
    print(f"ann       : {ann_path}")
    print(f"images    : {images_dir}")
    print(f"out_root  : {out_root}")

    coco = COCO(str(ann_path))
    if args.task == "segment":
        stats = convert_segment(coco, images_dir, out_root, args.include_crowd)
    else:
        stats = convert_pose(coco, images_dir, out_root, args.skip_zero_keypoints)

    summary_path = out_root / f"conversion_{args.task}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n转换完成")
    for k, v in stats.items():
        print(f"  {k:24s}: {v}")
    print(f"\nsummary: {summary_path}")
    print("\n下一步：")
    yaml_path = stats["yaml"]
    print(
        f'  python data_check/main.py --task {args.task} '
        f'--dataset-yaml "{yaml_path}" '
        f'--dataset-name mini_coco_{args.task}_datacheck '
        f'--split val --no-launch'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
