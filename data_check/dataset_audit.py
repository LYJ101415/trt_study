#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/dataset_audit.py
===========================

静态数据审计模块：把原 ``check_dataset.py`` 里 data_check 没有的能力
移植进来，并扩展到 detect / segment / pose 三种任务。

覆盖内容
--------
1. **标签格式检查**：列数、类别越界、NaN、w/h<=0、坐标越界、
   极小框、极端宽高比。
2. **图片检查**：损坏图片、EXIF 方向、异常颜色模式。
3. **配对检查**：缺标签、空标签、孤立标签、同名多扩展名。
4. **精确重复**：MD5 完全相同。
5. **近重复**：dHash 汉明距离 + 像素 MAD / 强差异像素占比二次确认，
   并给出“标注一致 / 标注冲突”结论。用分块索引加速，避免 O(N^2)。
6. **跨 split 泄漏**：同一张图同时出现在 train / val / test。
7. **COCO 交叉校验**：COCO JSON 与 YOLO 标签逐图对账。
8. **COCO 直接审计**：即使没有 YOLO 标签，也能检查 COCO 标注本身。
9. **统计图 + Markdown 报告**：给人看的结论汇总。

输出文件（都在 ``config.run_dir`` 下）
------------------------------------
- ``audit_issues_<task>_<split>.csv``
- ``audit_images_<task>_<split>.csv``
- ``audit_summary_<task>_<split>.json``
- ``duplicates_exact_<task>_<split>.csv``
- ``duplicates_near_<task>_<split>.csv``
- ``cross_split_leakage_<task>_<split>.csv``
- ``coco_yolo_crosscheck_<task>_<split>.csv``
- ``coco_audit_<task>_<split>.json``
- ``audit_plot_*.png``
- ``audit_report_<task>_<split>.md``

设计约束
--------
- 只读原始数据，不修改任何图片 / 标签。
- 任何单行错误只记录 issue，不中断整个审计。
- 不依赖 FiftyOne，因此可以在数据加载失败时单独运行。
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:  # 兼容 python data_check/dataset_audit.py 与 python -m data_check
    from .config import TaskConfig, load_dataset_yaml
    from .data_loader import (
        collect_images,
        find_label_path,
        resolve_dataset_root,
        resolve_split_source,
    )
except ImportError:  # pragma: no cover
    from config import TaskConfig, load_dataset_yaml  # type: ignore
    from data_loader import (  # type: ignore
        collect_images,
        find_label_path,
        resolve_dataset_root,
        resolve_split_source,
    )


logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# 与 check_dataset.py 保持一致的阈值
TINY_AREA = 1e-4
TINY_SIDE_PX = 2.0
EXTREME_ASPECT = 10.0
LARGE_AREA = 0.25
PIXEL_DIFF_THRESHOLD = 64


# ---------------------------------------------------------------------------
# 1. 数据结构
# ---------------------------------------------------------------------------

@dataclass
class AuditIssue:
    level: str          # INFO / WARN / ERROR
    split: str
    file: str
    line: int
    code: str
    message: str


@dataclass
class AuditObject:
    class_id: int
    label: str
    # 归一化 xyxy；segment 由多边形外接框得到
    x1: float
    y1: float
    x2: float
    y2: float
    area_norm: float = 0.0
    line_no: int = 0

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def aspect(self) -> float:
        return self.w / self.h if self.h > 0 else float("inf")


@dataclass
class AuditRecord:
    split: str
    image_path: Path
    label_path: Optional[Path] = None
    label_exists: bool = False
    label_empty: bool = False
    width: int = 0
    height: int = 0
    mode: str = ""
    exif_orientation: int = 1
    md5: str = ""
    dhash: int = 0
    objects: List[AuditObject] = field(default_factory=list)
    issues: List[AuditIssue] = field(default_factory=list)

    @property
    def image_ok(self) -> bool:
        return self.width > 0 and self.height > 0


# ---------------------------------------------------------------------------
# 2. 基础工具
# ---------------------------------------------------------------------------

def _md5_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def _dhash(path: Path, hash_size: int = 8) -> int:
    """64 bit dHash；失败返回 0。"""
    try:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        with Image.open(path) as im:
            im = im.convert("L").resize((hash_size + 1, hash_size), resample)
            if hasattr(im, "get_flattened_data"):
                pixels = list(im.get_flattened_data())
            else:
                pixels = list(im.getdata())
        bits = 0
        for row in range(hash_size):
            base = row * (hash_size + 1)
            for col in range(hash_size):
                bits = (bits << 1) | (
                    1 if pixels[base + col] > pixels[base + col + 1] else 0
                )
        return bits
    except Exception:
        return 0


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _pixel_diff_stats(path_a: Path, path_b: Path, size: int = 256) -> Tuple[float, float]:
    """缩放到 256x256 灰度后的 (MAD, 强差异像素占比)。失败返回 (inf, 1)。"""
    resample = getattr(Image, "Resampling", Image).LANCZOS
    try:
        with Image.open(path_a) as ia, Image.open(path_b) as ib:
            a = np.asarray(
                ia.convert("L").resize((size, size), resample), dtype=np.float32
            )
            b = np.asarray(
                ib.convert("L").resize((size, size), resample), dtype=np.float32
            )
        diff = np.abs(a - b)
        return float(diff.mean()), float((diff > PIXEL_DIFF_THRESHOLD).mean())
    except Exception:
        return float("inf"), 1.0


def _bbox_iou(a: AuditObject, b: AuditObject) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _detections_match(
    a: AuditRecord,
    b: AuditRecord,
    iou_thr: float = 0.5,
) -> bool:
    """两张图的标注是否一致（类别 + 位置）。"""
    da, db = a.objects, b.objects
    if len(da) != len(db):
        return False
    used = [False] * len(db)
    for oa in da:
        best_j, best_iou = -1, 0.0
        for j, ob in enumerate(db):
            if used[j] or ob.class_id != oa.class_id:
                continue
            iou = _bbox_iou(oa, ob)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j < 0 or best_iou < iou_thr:
            return False
        used[best_j] = True
    return True


def _add(
    issues: List[AuditIssue],
    level: str,
    split: str,
    file: str,
    code: str,
    message: str,
    line: int = 0,
) -> None:
    issues.append(AuditIssue(level, split, file, line, code, message))


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# 3. 标签解析
# ---------------------------------------------------------------------------

def _finite(v: float) -> bool:
    return math.isfinite(v)


def _parse_row(
    parts: Sequence[str],
    line_no: int,
    task: str,
    class_names: Sequence[str],
    kpt_shape: Optional[Sequence[int]],
    split: str,
    label_name: str,
    issues: List[AuditIssue],
) -> Optional[AuditObject]:
    """解析一行 YOLO 标签，返回 AuditObject；错误返回 None。"""
    try:
        cid_float = float(parts[0])
        cid = int(cid_float)
    except Exception:
        _add(issues, "ERROR", split, label_name, "bad_class_id",
             f"第 {line_no} 行 class_id 无法解析: {parts[0]!r}", line_no)
        return None

    if cid_float != cid:
        _add(issues, "WARN", split, label_name, "non_integer_class",
             f"第 {line_no} 行 class_id={parts[0]} 不是整数", line_no)
    if cid < 0:
        _add(issues, "ERROR", split, label_name, "negative_class",
             f"第 {line_no} 行 class_id={cid}", line_no)
        return None
    if class_names and cid >= len(class_names):
        _add(issues, "WARN", split, label_name, "class_out_of_names",
             f"第 {line_no} 行 class_id={cid} >= names 数量 {len(class_names)}",
             line_no)
        return None

    label = class_names[cid] if class_names else str(cid)

    # -------------------- 按任务解析 --------------------
    if task == "detect":
        if len(parts) == 6:
            _add(issues, "WARN", split, label_name, "six_fields",
                 f"第 {line_no} 行有 6 个字段，疑似带 confidence；按前 5 个解析",
                 line_no)
        elif len(parts) != 5:
            _add(issues, "ERROR", split, label_name, "bad_field_count",
                 f"第 {line_no} 行字段数={len(parts)}，detect 应为 5",
                 line_no)
            return None
        try:
            cx, cy, w, h = (float(x) for x in parts[1:5])
        except Exception:
            _add(issues, "ERROR", split, label_name, "parse_error",
                 f"第 {line_no} 行无法解析: {' '.join(parts)}", line_no)
            return None
        if not all(_finite(v) for v in (cx, cy, w, h)):
            _add(issues, "ERROR", split, label_name, "nan_value",
                 f"第 {line_no} 行包含 NaN/Inf", line_no)
            return None
        _check_box_values(cx, cy, w, h, line_no, split, label_name, issues)
        x1, y1 = cx - w / 2.0, cy - h / 2.0
        x2, y2 = cx + w / 2.0, cy + h / 2.0
        return AuditObject(cid, label, x1, y1, x2, y2, area_norm=w * h, line_no=line_no)

    if task == "segment":
        coords = parts[1:]
        if len(coords) < 6 or len(coords) % 2 != 0:
            _add(issues, "ERROR", split, label_name, "bad_field_count",
                 f"第 {line_no} 行字段数={len(parts)}，segment 应为 "
                 f"class + 偶数个坐标（至少 6 个）", line_no)
            return None
        pts: List[Tuple[float, float]] = []
        try:
            for i in range(0, len(coords), 2):
                pts.append((float(coords[i]), float(coords[i + 1])))
        except Exception:
            _add(issues, "ERROR", split, label_name, "parse_error",
                 f"第 {line_no} 行坐标无法解析", line_no)
            return None
        if not all(_finite(v) for p in pts for v in p):
            _add(issues, "ERROR", split, label_name, "nan_value",
                 f"第 {line_no} 行包含 NaN/Inf", line_no)
            return None
        for i, (x, y) in enumerate(pts):
            if not (0.0 <= x <= 1.0) or not (0.0 <= y <= 1.0):
                _add(issues, "WARN", split, label_name, "polygon_out_of_range",
                     f"第 {line_no} 行第 {i} 个点 ({x:.5f}, {y:.5f}) 超出 [0,1]",
                     line_no)
                break
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        area = _shoelace(pts)
        if area <= 1e-12:
            _add(issues, "WARN", split, label_name, "degenerate_polygon",
                 f"第 {line_no} 行多边形面积为 0", line_no)
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if bw * bh < TINY_AREA:
            _add(issues, "WARN", split, label_name, "tiny_area",
                 f"第 {line_no} 行多边形外接框面积={bw * bh:.8f} < {TINY_AREA}",
                 line_no)
        if bh > 0 and (bw / bh > EXTREME_ASPECT or bh / bw > EXTREME_ASPECT):
            _add(issues, "WARN", split, label_name, "extreme_aspect",
                 f"第 {line_no} 行外接框宽高比={bw / bh:.2f}", line_no)
        return AuditObject(cid, label, x1, y1, x2, y2, area_norm=area, line_no=line_no)

    if task == "pose":
        if kpt_shape is None:
            if len(parts) < 8 or (len(parts) - 5) % 3 != 0:
                _add(issues, "ERROR", split, label_name, "bad_field_count",
                     f"第 {line_no} 行无法推断 kpt_shape（列数={len(parts)}）",
                     line_no)
                return None
            num_kpts, dims = (len(parts) - 5) // 3, 3
        else:
            num_kpts = int(kpt_shape[0])
            dims = int(kpt_shape[1]) if len(kpt_shape) > 1 else 3
        expected = 5 + dims * num_kpts
        if len(parts) != expected:
            _add(issues, "ERROR", split, label_name, "bad_field_count",
                 f"第 {line_no} 行字段数={len(parts)}，pose 应为 {expected}"
                 f"（5 + {dims}*{num_kpts}）", line_no)
            return None
        try:
            cx, cy, w, h = (float(x) for x in parts[1:5])
            vals = [float(x) for x in parts[5:]]
        except Exception:
            _add(issues, "ERROR", split, label_name, "parse_error",
                 f"第 {line_no} 行无法解析", line_no)
            return None
        if not all(_finite(v) for v in [cx, cy, w, h] + vals):
            _add(issues, "ERROR", split, label_name, "nan_value",
                 f"第 {line_no} 行包含 NaN/Inf", line_no)
            return None
        _check_box_values(cx, cy, w, h, line_no, split, label_name, issues)
        # 关键点坐标越界检查（v=0 的点通常是 0 0 0，不告警）
        for k in range(num_kpts):
            off = k * dims
            x, y = vals[off], vals[off + 1]
            v = vals[off + 2] if dims == 3 else 2.0
            if v > 0 and (not (0.0 <= x <= 1.0) or not (0.0 <= y <= 1.0)):
                _add(issues, "WARN", split, label_name, "keypoint_out_of_range",
                     f"第 {line_no} 行第 {k} 个关键点 ({x:.5f}, {y:.5f}) 超出 [0,1]",
                     line_no)
                break
        x1, y1 = cx - w / 2.0, cy - h / 2.0
        x2, y2 = cx + w / 2.0, cy + h / 2.0
        return AuditObject(cid, label, x1, y1, x2, y2, area_norm=w * h, line_no=line_no)

    _add(issues, "ERROR", split, label_name, "unknown_task",
         f"未知 task={task!r}", line_no)
    return None


def _shoelace(points: Sequence[Tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    s = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _check_box_values(
    cx: float,
    cy: float,
    w: float,
    h: float,
    line_no: int,
    split: str,
    label_name: str,
    issues: List[AuditIssue],
) -> None:
    if w <= 0 or h <= 0:
        _add(issues, "ERROR", split, label_name, "non_positive_wh",
             f"第 {line_no} 行 w={w}, h={h}", line_no)
    if w > 1.0 or h > 1.0:
        _add(issues, "ERROR", split, label_name, "wh_over_one",
             f"第 {line_no} 行 w={w}, h={h}，可能未归一化", line_no)
    if not (0.0 <= cx <= 1.0) or not (0.0 <= cy <= 1.0):
        _add(issues, "WARN", split, label_name, "center_out_of_range",
             f"第 {line_no} 行 cx={cx}, cy={cy}", line_no)
    eps = 1e-6
    if (cx - w / 2 < -eps or cy - h / 2 < -eps
            or cx + w / 2 > 1 + eps or cy + h / 2 > 1 + eps):
        _add(issues, "WARN", split, label_name, "box_out_of_bounds",
             f"第 {line_no} 行框超出图像边界: cx={cx}, cy={cy}, w={w}, h={h}",
             line_no)
    if w * h < TINY_AREA:
        _add(issues, "WARN", split, label_name, "tiny_area",
             f"第 {line_no} 行归一化面积={w * h:.8f} < {TINY_AREA}", line_no)
    if w * h > LARGE_AREA:
        _add(issues, "WARN", split, label_name, "large_area",
             f"第 {line_no} 行面积占整图 {w * h:.2%} > {LARGE_AREA:.0%}", line_no)
    if h > 0 and (w / h > EXTREME_ASPECT or h / w > EXTREME_ASPECT):
        _add(issues, "WARN", split, label_name, "extreme_aspect",
             f"第 {line_no} 行宽高比={w / h:.2f}", line_no)


def _parse_label_file(
    label_path: Path,
    task: str,
    class_names: Sequence[str],
    kpt_shape: Optional[Sequence[int]],
    split: str,
    issues: List[AuditIssue],
) -> Tuple[List[AuditObject], bool]:
    objects: List[AuditObject] = []
    try:
        text = label_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        _add(issues, "ERROR", split, label_path.name, "label_read_error", repr(exc))
        return objects, False

    lines = text.splitlines()
    non_empty = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if not non_empty:
        return objects, True

    for line_no, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        obj = _parse_row(
            line.split(), line_no, task, class_names, kpt_shape,
            split, label_path.name, issues,
        )
        if obj is not None:
            objects.append(obj)
    return objects, False


# ---------------------------------------------------------------------------
# 4. 单个 split 扫描
# ---------------------------------------------------------------------------

def _scan_split(
    split: str,
    source: Path,
    root: Path,
    config: TaskConfig,
    class_names: Sequence[str],
    kpt_shape: Optional[Sequence[int]],
    issues: List[AuditIssue],
) -> List[AuditRecord]:
    all_images = collect_images(source, root=root)
    if not all_images:
        _add(issues, "ERROR", split, str(source), "no_images", "该 split 没有图片")
        return []

    # 孤立标注检查必须对比完整图片集合，否则 --limit 会把其余图片
    # 全部误判成 orphan_label。
    all_image_stems = {p.stem.lower() for p in all_images}

    images = all_images
    if config.limit and config.limit > 0:
        logger.warning("--limit=%d：%s 只检查前 %d 张，统计不完整",
                       config.limit, split, config.limit)
        images = images[: config.limit]

    records: List[AuditRecord] = []
    label_dirs: set[Path] = set()

    # 同名不同扩展名
    stem_exts: Dict[str, List[str]] = defaultdict(list)
    for p in images:
        stem_exts[p.stem.lower()].append(p.suffix.lower())
    for stem, exts in stem_exts.items():
        if len(exts) > 1:
            _add(issues, "WARN", split, stem, "duplicate_image_stem",
                 f"同名图片存在多个扩展名: {exts}")

    for idx, image_path in enumerate(images, 1):
        rec = AuditRecord(split=split, image_path=image_path)

        # 图片本身
        try:
            with Image.open(image_path) as im:
                rec.width, rec.height = im.size
                rec.mode = im.mode
                try:
                    exif = im.getexif()
                    orientation = exif.get(274, 1) if exif else 1
                    rec.exif_orientation = int(orientation or 1)
                    if rec.exif_orientation not in (None, 1):
                        _add(issues, "WARN", split, image_path.name,
                             "exif_orientation",
                             f"EXIF orientation={rec.exif_orientation}，"
                             "训练前建议统一转正")
                except Exception:
                    pass
                im.verify()
        except Exception as exc:
            _add(issues, "ERROR", split, image_path.name, "corrupt_image", repr(exc))
            rec.width = rec.height = 0
        else:
            if rec.mode not in ("RGB", "L"):
                _add(issues, "WARN", split, image_path.name, "unusual_mode",
                     f"图像 mode={rec.mode}，通常应为 RGB")

        rec.md5 = _md5_file(image_path)
        rec.dhash = _dhash(image_path)

        # 标签
        label_path, exists = find_label_path(image_path, root)
        rec.label_path = label_path
        rec.label_exists = exists
        if exists:
            label_dirs.add(label_path.parent)
            rec.objects, rec.label_empty = _parse_label_file(
                label_path, config.task, class_names, kpt_shape, split, issues
            )
            if rec.label_empty:
                _add(issues, "INFO", split, image_path.name, "empty_label",
                     "标签文件为空（按负样本处理）")
        else:
            _add(issues, "WARN", split, image_path.name, "missing_label_file",
                 "没有同名 txt；YOLO 中通常视为负样本，请确认是否符合预期")
            # 记录一个可能存在的 labels 目录，供孤立标注检查
            label_dirs.add(
                root / "labels" / image_path.parent.name
            )

        # 像素级检查
        if rec.image_ok:
            for obj in rec.objects:
                w_px = obj.w * rec.width
                h_px = obj.h * rec.height
                if w_px < TINY_SIDE_PX or h_px < TINY_SIDE_PX:
                    _add(issues, "WARN", split, image_path.name, "tiny_box_px",
                         f"第 {obj.line_no} 行框只有 {w_px:.1f}x{h_px:.1f} 像素",
                         obj.line_no)
                if obj.area_norm > LARGE_AREA:
                    pass  # 已在行级检查里告警

        rec.issues = [it for it in issues if it.split == split
                      and it.file == image_path.name]
        records.append(rec)

        if idx % 500 == 0 or idx == len(images):
            logger.info("[audit] %s: 已扫描 %d / %d 张", split, idx, len(images))

    # 孤立标注：labels 目录里有 txt 但没有同名图片
    for ld in sorted(label_dirs):
        if not ld.is_dir():
            continue
        for lp in sorted(ld.glob("*.txt")):
            if lp.stem.lower() not in all_image_stems:
                _add(issues, "ERROR", split, lp.name, "orphan_label",
                     f"存在标注文件但没有同名图片: {lp}")

    return records


# ---------------------------------------------------------------------------
# 5. 重复 / 泄漏
# ---------------------------------------------------------------------------

def _near_dup_candidates(
    records: Sequence[AuditRecord],
    max_hamming: int,
) -> List[Tuple[int, int]]:
    """用 4 段 16bit 分块索引找 dHash 距离 <= max_hamming 的候选对。

    原理：64bit 分成 4 段，距离 <= 6 时，必有一段只差 <= 1 bit
    （抽屉原理）。因此索引每段的原值和 16 个“翻转 1 bit”的变体，
    即可覆盖所有可能对，避免 O(N^2)。
    """
    index: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    valid = [(i, r.dhash) for i, r in enumerate(records) if r.dhash]
    for i, h in valid:
        for c in range(4):
            val = (h >> (c * 16)) & 0xFFFF
            index[(c, val)].append(i)
            for b in range(16):
                index[(c, val ^ (1 << b))].append(i)

    pairs: set[Tuple[int, int]] = set()
    for i, h in valid:
        cands: set[int] = set()
        for c in range(4):
            val = (h >> (c * 16)) & 0xFFFF
            cands.update(index.get((c, val), ()))
        for j in cands:
            if j <= i:
                continue
            if _hamming(h, records[j].dhash) <= max_hamming:
                pairs.add((i, j))
    return sorted(pairs)


def check_duplicates(
    records: Sequence[AuditRecord],
    config: TaskConfig,
    issues: List[AuditIssue],
) -> Dict[str, Any]:
    # --- 精确重复 ---
    by_md5: Dict[str, List[AuditRecord]] = defaultdict(list)
    for r in records:
        if r.md5:
            by_md5[r.md5].append(r)
    exact_groups = [g for g in by_md5.values() if len(g) > 1]
    exact_cross = [g for g in exact_groups if len({r.split for r in g}) > 1]

    for g in exact_groups:
        desc = ", ".join(f"{r.split}/{r.image_path.name}" for r in g)
        _add(issues, "ERROR" if len({r.split for r in g}) > 1 else "WARN",
             g[0].split, g[0].image_path.name, "exact_duplicate", desc)

    exact_rows = [
        {
            "md5": g[0].md5,
            "count": len(g),
            "cross_split": int(len({r.split for r in g}) > 1),
            "files": "; ".join(f"{r.split}/{r.image_path.name}" for r in g),
        }
        for g in exact_groups
    ]

    # --- 近重复 ---
    near_rows: List[Dict[str, Any]] = []
    near_pairs: List[Dict[str, Any]] = []
    if config.near_dup:
        pairs = _near_dup_candidates(records, config.near_dup_hamming)
        logger.info("[audit] dHash 候选对: %d", len(pairs))

        for i, j in pairs:
            a, b = records[i], records[j]
            if a.md5 and a.md5 == b.md5:
                continue
            dist = _hamming(a.dhash, b.dhash)
            mad, diff_ratio = _pixel_diff_stats(a.image_path, b.image_path)
            image_similar = (
                mad <= config.near_dup_mad
                and diff_ratio <= config.near_dup_diff_ratio
            )
            labels_match = _detections_match(a, b) if image_similar else False
            duplicate = bool(image_similar and labels_match)
            conflict = bool(image_similar and not labels_match)
            cross = a.split != b.split

            row = {
                "a": f"{a.split}/{a.image_path.name}",
                "b": f"{b.split}/{b.image_path.name}",
                "a_split": a.split,
                "b_split": b.split,
                "a_path": str(a.image_path),
                "b_path": str(b.image_path),
                "hamming": dist,
                "pixel_mad": round(mad, 3),
                "diff_ratio": round(diff_ratio, 6),
                "image_similar": int(image_similar),
                "labels_match": int(labels_match),
                "is_duplicate": int(duplicate),
                "label_conflict": int(conflict),
                "cross_split": int(cross),
            }
            near_rows.append(row)
            near_pairs.append(row)

            if len(near_rows) >= config.near_dup_max_pairs:
                _add(issues, "WARN", "-", "-", "near_dup_truncated",
                     f"近重复候选对超过 {config.near_dup_max_pairs}，已截断")
                break

        for p in near_rows:
            desc = (f"{p['a']} <-> {p['b']} (Hamming={p['hamming']}, "
                    f"MAD={p['pixel_mad']}, diff_ratio={p['diff_ratio']})")
            a_name = p["a"].rsplit("/", 1)[-1]
            if p["cross_split"] and p["is_duplicate"]:
                _add(issues, "WARN", p["a_split"], a_name,
                     "near_duplicate_cross_split", desc)
            elif p["cross_split"] and p["label_conflict"]:
                _add(issues, "WARN", p["a_split"], a_name,
                     "similar_background_label_conflict",
                     f"{desc}；图像几乎一致但标注不同，建议人工复核")
            elif not p["cross_split"] and p["is_duplicate"]:
                _add(issues, "WARN", p["a_split"], a_name,
                     "near_duplicate_same_split", desc)

    # --- 跨 split 泄漏汇总 ---
    leakage_rows: List[Dict[str, Any]] = []
    for g in exact_groups:
        splits = sorted({r.split for r in g})
        if len(splits) > 1:
            leakage_rows.append({
                "type": "exact_md5",
                "splits": ",".join(splits),
                "files": "; ".join(f"{r.split}/{r.image_path.name}" for r in g),
                "detail": g[0].md5,
            })
    for p in near_rows:
        if p["cross_split"] and p["image_similar"]:
            leakage_rows.append({
                "type": "near_duplicate",
                "splits": f"{p['a_split']},{p['b_split']}",
                "files": f"{p['a']}; {p['b']}",
                "detail": f"Hamming={p['hamming']}, MAD={p['pixel_mad']}",
            })

    for row in leakage_rows:
        _add(issues, "WARN", "-", "-", "cross_split_leakage",
             f"{row['type']}: {row['files']}")

    return {
        "exact_groups": len(exact_groups),
        "exact_cross_split_groups": len(exact_cross),
        "exact_rows": exact_rows,
        "near_pair_count": len(near_rows),
        "near_rows": near_rows,
        "near_duplicate_count": sum(p["is_duplicate"] for p in near_rows),
        "near_label_conflict_count": sum(p["label_conflict"] for p in near_rows),
        "near_cross_split_pairs": sum(
            1 for p in near_rows if p["cross_split"] and p["is_duplicate"]
        ),
        "near_cross_split_label_conflicts": sum(
            1 for p in near_rows if p["cross_split"] and p["label_conflict"]
        ),
        "leakage_rows": leakage_rows,
        "near_enabled": bool(config.near_dup),
    }


# ---------------------------------------------------------------------------
# 6. 统计
# ---------------------------------------------------------------------------

def compute_statistics(
    records: Sequence[AuditRecord],
    class_names: Sequence[str],
) -> Dict[str, Any]:
    class_counts: Counter = Counter()
    image_counts: Counter = Counter()
    areas: List[float] = []
    aspects: List[float] = []
    centers: List[Tuple[float, float]] = []
    objects_per_image: List[int] = []
    widths: List[int] = []
    heights: List[int] = []

    for r in records:
        objects_per_image.append(len(r.objects))
        if r.image_ok:
            widths.append(r.width)
            heights.append(r.height)
        for label in {o.label for o in r.objects}:
            image_counts[label] += 1
        for o in r.objects:
            class_counts[o.label] += 1
            areas.append(o.area_norm)
            if o.h > 0:
                aspects.append(o.aspect)
                centers.append(((o.x1 + o.x2) / 2.0, (o.y1 + o.y2) / 2.0))

    observed = set(class_counts)
    all_classes = list(dict.fromkeys(list(class_names) + sorted(observed)))
    positive = [class_counts[c] for c in all_classes if class_counts.get(c, 0) > 0]

    return {
        "num_images": len(records),
        "num_corrupt_images": sum(1 for r in records if not r.image_ok),
        "num_objects": sum(len(r.objects) for r in records),
        "num_negative_images": sum(1 for r in records if not r.objects),
        "num_classes": len(all_classes),
        "class_counts": {c: int(class_counts.get(c, 0)) for c in all_classes},
        "class_image_counts": {c: int(image_counts.get(c, 0)) for c in all_classes},
        "class_imbalance_ratio": (
            round(max(positive) / min(positive), 4)
            if len(positive) >= 2 and min(positive) > 0 else None
        ),
        "objects_per_image_mean": (
            round(sum(objects_per_image) / len(objects_per_image), 4)
            if objects_per_image else 0.0
        ),
        "objects_per_image_max": max(objects_per_image) if objects_per_image else 0,
        "image_width_min": min(widths) if widths else 0,
        "image_width_max": max(widths) if widths else 0,
        "image_height_min": min(heights) if heights else 0,
        "image_height_max": max(heights) if heights else 0,
        "bbox_area_norm_mean": round(float(np.mean(areas)), 8) if areas else 0.0,
        "aspect_mean": round(float(np.mean(aspects)), 4) if aspects else 0.0,
        "aspect_median": round(float(np.median(aspects)), 4) if aspects else 0.0,
        # 以下仅用于画图，写 JSON 前会删掉
        "_areas": areas,
        "_aspects": aspects,
        "_centers": centers,
        "_objects_per_image": objects_per_image,
        "_widths": widths,
        "_heights": heights,
    }


def _plot_statistics(
    stats: Dict[str, Any],
    out_dir: Path,
    task: str,
    split: str,
) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("matplotlib 不可用，跳过审计统计图: %s", exc)
        return []

    saved: List[str] = []
    prefix = f"audit_plot_{task}_{split}"

    def save(fig, name: str) -> None:
        path = out_dir / f"{prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        saved.append(str(path))

    # 1. 类别分布
    counts = stats.get("class_counts") or {}
    if counts:
        items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:30]
        fig, ax = plt.subplots(figsize=(max(6, len(items) * 0.4), 4))
        ax.bar([k for k, _ in items], [v for _, v in items], color="#4C78A8")
        ax.set_title("Class distribution")
        ax.set_ylabel("objects")
        ax.tick_params(axis="x", rotation=75, labelsize=8)
        save(fig, "class_distribution")

    # 2. 面积直方图
    areas = stats.get("_areas") or []
    if areas:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(areas, bins=50, color="#F58518")
        ax.set_title("Normalized bbox area distribution")
        ax.set_xlabel("area (normalized)")
        ax.set_ylabel("objects")
        save(fig, "area_hist")

    # 3. 宽高比直方图
    aspects = [a for a in (stats.get("_aspects") or []) if math.isfinite(a)]
    if aspects:
        fig, ax = plt.subplots(figsize=(6, 4))
        clipped = [min(a, 20.0) for a in aspects]
        ax.hist(clipped, bins=50, color="#54A24B")
        ax.set_title("Bbox aspect ratio (w/h, clipped at 20)")
        ax.set_xlabel("aspect")
        ax.set_ylabel("objects")
        save(fig, "aspect_hist")

    # 4. 每图实例数
    opi = stats.get("_objects_per_image") or []
    if opi:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(opi, bins=min(30, max(5, max(opi) + 1)), color="#B279A2")
        ax.set_title("Objects per image")
        ax.set_xlabel("objects")
        ax.set_ylabel("images")
        save(fig, "objects_per_image")

    # 5. 图片尺寸
    widths = stats.get("_widths") or []
    heights = stats.get("_heights") or []
    if widths and heights:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(widths, heights, s=8, alpha=0.4, color="#E45756")
        ax.set_title("Image size distribution")
        ax.set_xlabel("width")
        ax.set_ylabel("height")
        save(fig, "image_sizes")

    # 6. 框中心热力图
    centers = stats.get("_centers") or []
    if centers:
        fig, ax = plt.subplots(figsize=(5, 5))
        xs = [c[0] for c in centers]
        ys = [c[1] for c in centers]
        h = ax.hist2d(xs, ys, bins=32, range=[[0, 1], [0, 1]], cmap="magma")
        fig.colorbar(h[3], ax=ax)
        ax.invert_yaxis()
        ax.set_title("Bbox center heatmap")
        save(fig, "center_heatmap")

    return saved


# ---------------------------------------------------------------------------
# 7. COCO 审计 + 交叉校验
# ---------------------------------------------------------------------------

def _load_coco(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_coco_image(
    file_name: str,
    coco_images: Optional[Path],
    ann_path: Path,
) -> Optional[Path]:
    """根据 COCO 的 ``file_name`` 找到本地图片文件（不依赖 FiftyOne）。"""
    raw = Path(str(file_name))
    candidates: List[Path] = []

    if raw.is_absolute():
        candidates.append(raw)
    if coco_images is not None:
        candidates.extend([Path(coco_images) / raw, Path(coco_images) / raw.name])
    candidates.extend([
        ann_path.parent / raw,
        ann_path.parent.parent / raw,
        ann_path.parent.parent / raw.name,
        ann_path.parent / raw.name,
    ])

    seen = set()
    for c in candidates:
        key = str(c).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if c.is_file():
                return c.resolve()
        except OSError:
            continue
    return None


def _scan_coco_images(
    config: TaskConfig,
    coco: Dict[str, Any],
    split: str,
    issues: List[AuditIssue],
) -> List[AuditRecord]:
    """COCO-only 模式下扫描图片，生成与 ``_scan_split`` 同构的 records。

    图片元信息（宽高 / mode / EXIF / md5 / dhash）直接从文件读取；GT 对象
    由 COCO 的 bbox 转成归一化 xyxy。COCO 没有 YOLO 标签文件，因此
    ``label_path`` 为空、``label_exists=False``（逐图对象数和类别分布仍会
    正常写入 ``audit_images_*.csv``）。
    """
    images = list(coco.get("images", []) or [])
    anns = list(coco.get("annotations", []) or [])
    cats = list(coco.get("categories", []) or [])
    if not images:
        _add(issues, "ERROR", split, "-", "coco_no_images",
             "COCO JSON 中没有 images")
        return []
    if not cats:
        _add(issues, "ERROR", split, "-", "coco_no_categories",
             "COCO JSON 中没有 categories")
        return []

    cats_sorted = sorted(cats, key=lambda c: int(c.get("id", -1)))
    cat_id_to_name = {int(c["id"]): str(c.get("name", c["id"])) for c in cats_sorted}
    cat_id_to_idx = {int(c["id"]): i for i, c in enumerate(cats_sorted)}

    by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in anns:
        try:
            by_image[int(a.get("image_id", -1))].append(a)
        except Exception:
            continue

    ann_path = Path(config.coco_ann)
    coco_images = Path(config.coco_images) if config.coco_images else None

    if config.limit and config.limit > 0:
        logger.warning("--limit=%d：COCO 审计只检查前 %d 张", config.limit, config.limit)
        images = images[: config.limit]

    records: List[AuditRecord] = []
    for idx, im in enumerate(images, 1):
        file_name = str(im.get("file_name", ""))
        image_path = _resolve_coco_image(file_name, coco_images, ann_path)
        if image_path is None:
            _add(issues, "ERROR", split, file_name, "coco_missing_image_file",
                 f"找不到 COCO 图片：coco_images={coco_images}")
            continue

        coco_w = int(im.get("width", 0) or 0)
        coco_h = int(im.get("height", 0) or 0)

        rec = AuditRecord(split=split, image_path=image_path)
        rec.label_exists = False  # COCO 模式没有 YOLO txt

        try:
            with Image.open(image_path) as pil_im:
                rec.width, rec.height = pil_im.size
                rec.mode = pil_im.mode
                try:
                    exif = pil_im.getexif()
                    orientation = exif.get(274, 1) if exif else 1
                    rec.exif_orientation = int(orientation or 1)
                    if rec.exif_orientation not in (None, 1):
                        _add(issues, "WARN", split, image_path.name,
                             "exif_orientation",
                             f"EXIF orientation={rec.exif_orientation}，"
                             "训练前建议统一转正")
                except Exception:
                    pass
                pil_im.verify()
        except Exception as exc:
            _add(issues, "ERROR", split, image_path.name, "corrupt_image", repr(exc))
            rec.width = rec.height = 0
        else:
            if rec.mode not in ("RGB", "L"):
                _add(issues, "WARN", split, image_path.name, "unusual_mode",
                     f"图像 mode={rec.mode}，通常应为 RGB")

        rec.md5 = _md5_file(image_path)
        rec.dhash = _dhash(image_path)

        width = rec.width if rec.width > 0 else coco_w
        height = rec.height if rec.height > 0 else coco_h
        image_id = int(im.get("id", -1))

        for a in by_image.get(image_id, []):
            if int(a.get("iscrowd", 0)) == 1 and not config.coco_include_crowd:
                continue
            cid = int(a.get("category_id", -1))
            if cid not in cat_id_to_name:
                continue
            bbox = a.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            try:
                x, y, w, h = (float(v) for v in bbox)
            except Exception:
                continue
            if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                continue
            if width <= 0 or height <= 0:
                continue
            x1 = x / width
            y1 = y / height
            x2 = (x + w) / width
            y2 = (y + h) / height
            rec.objects.append(AuditObject(
                class_id=cat_id_to_idx.get(cid, cid),
                label=cat_id_to_name[cid],
                x1=x1, y1=y1, x2=x2, y2=y2,
                area_norm=(w / width) * (h / height),
                line_no=0,
            ))

        records.append(rec)
        if idx % 500 == 0 or idx == len(images):
            logger.info("[audit] %s: 已扫描 COCO 图片 %d / %d", split, idx, len(images))

    return records


def audit_coco_annotation(
    coco: Dict[str, Any],
    config: TaskConfig,
    issues: List[AuditIssue],
) -> Dict[str, Any]:
    images = coco.get("images", []) or []
    anns = coco.get("annotations", []) or []
    cats = coco.get("categories", []) or []
    cat_ids = {int(c["id"]) for c in cats}

    issue_count = Counter()
    missing_image_id = 0
    bad_bbox = 0
    bad_category = 0
    crowd = 0
    no_seg = 0
    no_kpt = 0
    bad_kpt_len = 0
    zero_kpt = 0

    for a in anns:
        issue_count["total"] += 1
        if "image_id" not in a:
            missing_image_id += 1
        cid = int(a.get("category_id", -1))
        if cid not in cat_ids:
            bad_category += 1
        if int(a.get("iscrowd", 0)) == 1:
            crowd += 1
        bbox = a.get("bbox")
        if not bbox or len(bbox) != 4:
            bad_bbox += 1
        else:
            x, y, w, h = (float(v) for v in bbox)
            if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                bad_bbox += 1

        if config.task == "segment":
            seg = a.get("segmentation")
            if not seg:
                no_seg += 1
        elif config.task == "pose":
            kp = a.get("keypoints")
            if not kp:
                no_kpt += 1
            elif len(kp) % 3 != 0:
                bad_kpt_len += 1
            elif all(float(kp[i + 2]) == 0 for i in range(0, len(kp), 3)):
                zero_kpt += 1

    if missing_image_id:
        _add(issues, "ERROR", "-", config.coco_ann.name, "coco_missing_image_id",
             f"{missing_image_id} 条 annotation 缺少 image_id")
    if bad_bbox:
        _add(issues, "ERROR", "-", config.coco_ann.name, "coco_bad_bbox",
             f"{bad_bbox} 条 annotation 的 bbox 非法（缺字段 / w<=0 / NaN）")
    if bad_category:
        _add(issues, "WARN", "-", config.coco_ann.name, "coco_bad_category",
             f"{bad_category} 条 annotation 的 category_id 不在 categories 中")
    if config.task == "segment" and no_seg:
        _add(issues, "WARN", "-", config.coco_ann.name, "coco_no_segmentation",
             f"{no_seg} 条 annotation 没有 segmentation")
    if config.task == "pose":
        if no_kpt:
            _add(issues, "WARN", "-", config.coco_ann.name, "coco_no_keypoints",
                 f"{no_kpt} 条 annotation 没有 keypoints")
        if bad_kpt_len:
            _add(issues, "ERROR", "-", config.coco_ann.name, "coco_bad_keypoints",
                 f"{bad_kpt_len} 条 annotation 的 keypoints 长度不是 3 的倍数")
        if zero_kpt:
            _add(issues, "INFO", "-", config.coco_ann.name, "coco_zero_keypoints",
                 f"{zero_kpt} 条 annotation 的 num_keypoints=0")

    return {
        "annotation_file": str(config.coco_ann),
        "num_images": len(images),
        "num_annotations": len(anns),
        "num_categories": len(cats),
        "num_crowd": crowd,
        "missing_image_id": missing_image_id,
        "bad_bbox": bad_bbox,
        "bad_category": bad_category,
        "no_segmentation": no_seg,
        "no_keypoints": no_kpt,
        "bad_keypoint_length": bad_kpt_len,
        "zero_keypoint_annotations": zero_kpt,
        "categories": [
            {"id": int(c.get("id", -1)), "name": str(c.get("name", ""))}
            for c in cats
        ],
    }


def crosscheck_coco_yolo(
    coco: Dict[str, Any],
    records: Sequence[AuditRecord],
    config: TaskConfig,
    issues: List[AuditIssue],
) -> List[Dict[str, Any]]:
    """逐图比较 COCO 标注数与 YOLO 标注数。"""
    images = {int(im["id"]): im for im in coco.get("images", []) or []}
    coco_counts: Counter = Counter()
    for a in coco.get("annotations", []) or []:
        if int(a.get("iscrowd", 0)) == 1 and not config.coco_include_crowd:
            continue
        coco_counts[int(a.get("image_id", -1))] += 1

    # COCO file_name 可能是 "val2017/xxx.jpg" 或 "xxx.jpg"
    by_stem: Dict[str, Tuple[str, int]] = {}
    for im_id, im in images.items():
        name = str(im.get("file_name", ""))
        stem = Path(name).stem.lower()
        by_stem[stem] = (name, int(coco_counts.get(im_id, 0)))

    rows: List[Dict[str, Any]] = []
    for r in records:
        key = r.image_path.stem.lower()
        if key not in by_stem:
            rows.append({
                "image": r.image_path.name,
                "split": r.split,
                "yolo_count": len(r.objects),
                "coco_count": "",
                "delta": "",
                "note": "not_in_coco",
            })
            continue
        name, n = by_stem[key]
        delta = len(r.objects) - n
        rows.append({
            "image": r.image_path.name,
            "split": r.split,
            "yolo_count": len(r.objects),
            "coco_count": n,
            "delta": delta,
            "note": "" if delta == 0 else "count_mismatch",
        })
        if delta != 0:
            _add(issues, "WARN", r.split, r.image_path.name,
                 "coco_yolo_count_mismatch",
                 f"YOLO={len(r.objects)}，COCO={n}，差值={delta}")

    matched = [r for r in rows if r["note"] != "not_in_coco"]
    mismatch = [r for r in rows if r["note"] == "count_mismatch"]
    if mismatch:
        _add(issues, "WARN", "-", "-", "coco_yolo_mismatch_summary",
             f"{len(mismatch)} / {len(matched)} 张图的 COCO 与 YOLO 标注数不一致")
    return rows


# ---------------------------------------------------------------------------
# 8. Markdown 报告
# ---------------------------------------------------------------------------

def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def write_markdown_report(
    path: Path,
    config: TaskConfig,
    stats: Dict[str, Any],
    issues: Sequence[AuditIssue],
    duplicates: Dict[str, Any],
    coco_stats: Optional[Dict[str, Any]] = None,
    crosscheck_rows: Optional[Sequence[Dict[str, Any]]] = None,
    plot_files: Optional[Sequence[str]] = None,
) -> None:
    level_counts = Counter(i.level for i in issues)
    code_counts = Counter(i.code for i in issues)

    lines: List[str] = []
    lines.append(f"# data_check 数据审计报告")
    lines.append("")
    lines.append(f"- 任务：`{config.task}`")
    lines.append(f"- split：`{config.split}`")
    lines.append(f"- 数据集：`{config.resolved_dataset_name}`")
    if config.coco_ann:
        lines.append(f"- COCO annotation：`{config.coco_ann}`")
    lines.append("")

    yolo_records = int(stats.get("num_images", 0) or 0)
    mode = "YOLO + COCO" if (yolo_records and coco_stats) else (
        "COCO" if coco_stats and not yolo_records else "YOLO"
    )
    lines.append(f"## 1. 总览（{mode}）")
    lines.append("")
    if yolo_records or not coco_stats:
        lines.append(_md_table(
            ["项目", "数值"],
            [
                ["图片数", stats.get("num_images", 0)],
                ["损坏图片数", stats.get("num_corrupt_images", 0)],
                ["标注对象数", stats.get("num_objects", 0)],
                ["负样本数", stats.get("num_negative_images", 0)],
                ["类别数", stats.get("num_classes", 0)],
                ["类别不平衡比", stats.get("class_imbalance_ratio")],
                ["每图实例数均值", stats.get("objects_per_image_mean")],
                ["每图实例数最大值", stats.get("objects_per_image_max")],
                ["INFO / WARN / ERROR",
                 f"{level_counts.get('INFO', 0)} / "
                 f"{level_counts.get('WARN', 0)} / "
                 f"{level_counts.get('ERROR', 0)}"],
            ],
        ))
    if coco_stats and not yolo_records:
        lines.append(_md_table(
            ["项目", "数值"],
            [
                ["COCO 图片数", coco_stats.get("num_images", 0)],
                ["COCO annotation 数", coco_stats.get("num_annotations", 0)],
                ["COCO 类别数", coco_stats.get("num_categories", 0)],
                ["crowd 标注数", coco_stats.get("num_crowd", 0)],
                ["INFO / WARN / ERROR",
                 f"{level_counts.get('INFO', 0)} / "
                 f"{level_counts.get('WARN', 0)} / "
                 f"{level_counts.get('ERROR', 0)}"],
            ],
        ))
        lines.append("")
        lines.append("> 本次为 COCO 模式：未扫描 YOLO 标签，"
                     "因此图片 MD5 / 近重复 / 跨 split 泄漏统计为 0 或不适用。")
    lines.append("")

    if stats.get("class_counts"):
        lines.append("## 2. 类别分布")
        lines.append("")
        items = sorted(stats["class_counts"].items(), key=lambda kv: kv[1], reverse=True)
        lines.append(_md_table(
            ["类别", "实例数", "出现图片数"],
            [
                [k, v, stats.get("class_image_counts", {}).get(k, 0)]
                for k, v in items
            ],
        ))
        lines.append("")

    lines.append("## 3. 问题统计（按类型）")
    lines.append("")
    if code_counts:
        lines.append(_md_table(
            ["问题代码", "数量"],
            [[k, v] for k, v in code_counts.most_common()],
        ))
    else:
        lines.append("未发现问题。")
    lines.append("")

    lines.append("## 4. 重复与泄漏")
    lines.append("")
    lines.append(_md_table(
        ["项目", "数值"],
        [
            ["MD5 精确重复组数", duplicates.get("exact_groups", 0)],
            ["精确重复跨 split 组数", duplicates.get("exact_cross_split_groups", 0)],
            ["dHash 近重复对（含弱候选）", duplicates.get("near_pair_count", 0)],
            ["确认近重复对", duplicates.get("near_duplicate_count", 0)],
            ["近重复但标注冲突", duplicates.get("near_label_conflict_count", 0)],
            ["近重复跨 split 对", duplicates.get("near_cross_split_pairs", 0)],
            ["跨 split 泄漏条目", len(duplicates.get("leakage_rows", []))],
        ],
    ))
    lines.append("")

    if coco_stats:
        lines.append("## 5. COCO 标注审计")
        lines.append("")
        lines.append(_md_table(
            ["项目", "数值"],
            [
                ["图片数", coco_stats.get("num_images", 0)],
                ["annotation 数", coco_stats.get("num_annotations", 0)],
                ["类别数", coco_stats.get("num_categories", 0)],
                ["crowd 标注数", coco_stats.get("num_crowd", 0)],
                ["非法 bbox", coco_stats.get("bad_bbox", 0)],
                ["未知 category_id", coco_stats.get("bad_category", 0)],
                ["缺少 segmentation", coco_stats.get("no_segmentation", 0)],
                ["缺少 keypoints", coco_stats.get("no_keypoints", 0)],
                ["零关键点标注", coco_stats.get("zero_keypoint_annotations", 0)],
            ],
        ))
        lines.append("")

    if crosscheck_rows:
        mismatch = [r for r in crosscheck_rows if r.get("note") == "count_mismatch"]
        not_in = [r for r in crosscheck_rows if r.get("note") == "not_in_coco"]
        lines.append("## 6. COCO ↔ YOLO 对账")
        lines.append("")
        lines.append(f"- 参与对账图片：{len(crosscheck_rows)}")
        lines.append(f"- 数量不一致：{len(mismatch)}")
        lines.append(f"- 不在 COCO 中：{len(not_in)}")
        if mismatch:
            lines.append("")
            lines.append(_md_table(
                ["图片", "YOLO", "COCO", "差值"],
                [
                    [r["image"], r["yolo_count"], r["coco_count"], r["delta"]]
                    for r in mismatch[:30]
                ],
            ))
        lines.append("")

    lines.append("## 7. 明细文件")
    lines.append("")
    for name in [
        f"audit_issues_{config.task}_{config.split}.csv",
        f"audit_images_{config.task}_{config.split}.csv",
        f"audit_summary_{config.task}_{config.split}.json",
        f"duplicates_exact_{config.task}_{config.split}.csv",
        f"duplicates_near_{config.task}_{config.split}.csv",
        f"cross_split_leakage_{config.task}_{config.split}.csv",
        f"coco_yolo_crosscheck_{config.task}_{config.split}.csv",
        f"coco_audit_{config.task}_{config.split}.json",
    ]:
        lines.append(f"- `{name}`")
    if plot_files:
        lines.append("")
        lines.append("## 8. 统计图")
        lines.append("")
        for p in plot_files:
            lines.append(f"- `{Path(p).name}`")

    lines.append("")
    lines.append("> 说明：审计只读取原始数据，不会修改图片或标签。"
                 "WARN 建议人工确认，ERROR 通常需要修复。")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 9. 入口
# ---------------------------------------------------------------------------

def run_dataset_audit(
    config: TaskConfig,
    splits: Optional[Sequence[str]] = None,
    coco: Optional[Dict[str, Any]] = None,
    audit_yolo: bool = True,
) -> Dict[str, Any]:
    """执行静态审计，返回 summary dict；同时写出所有报告文件。

    Parameters
    ----------
    config:
        必须已经 validate。
    splits:
        要检查的 split。默认只检查 ``config.split``；当
        ``config.audit_all_splits=True`` 时检查 YAML 中存在的
        train / val / test。
    coco:
        已加载的 COCO dict（可选），避免重复读大 JSON。
    audit_yolo:
        是否扫描 YOLO 标签。COCO-only 模式传 ``False``，避免误扫默认 YAML。
    """
    out_dir = config.ensure_dirs()
    issues: List[AuditIssue] = []
    class_names: List[str] = []
    kpt_shape: Optional[Sequence[int]] = None
    records: List[AuditRecord] = []
    audit_summary: Dict[str, Any] = {
        "task": config.task,
        "split": config.split,
        "splits_audited": [],
    }

    # ---------------- YOLO 侧 ----------------
    yaml_data: Dict[str, Any] = {}
    if audit_yolo and config.dataset_yaml and Path(config.dataset_yaml).is_file():
        try:
            yaml_data = load_dataset_yaml(config.dataset_yaml)
            class_names = [str(n) for n in yaml_data.get("names", [])]
            kpt_shape = yaml_data.get("kpt_shape")
            root = resolve_dataset_root(config.dataset_yaml, yaml_data)
            split_names = list(splits) if splits else (
                ["train", "val", "test"] if config.audit_all_splits
                else [config.split]
            )
            for split in split_names:
                split_value = yaml_data.get(split)
                if split_value is None:
                    if config.audit_all_splits:
                        logger.info("[audit] YAML 中没有 split=%s，跳过", split)
                    continue
                try:
                    source = resolve_split_source(
                        root, config.dataset_yaml, split_value
                    )
                except Exception as exc:
                    _add(issues, "WARN", split, "-", "split_not_found", str(exc))
                    continue
                audit_summary["splits_audited"].append(split)
                records.extend(_scan_split(
                    split, source, root, config, class_names, kpt_shape, issues
                ))
        except Exception as exc:
            logger.warning("[audit] YOLO 数据扫描失败: %s", exc)
            _add(issues, "ERROR", "-", "-", "yolo_scan_failed", str(exc))

    # ---------------- COCO 图片扫描（COCO-only 模式补充 records） ----------------
    # YOLO 模式（audit_yolo=True）下 records 已由 _scan_split 填充；COCO-only
    # 模式（--coco-ann 且不扫 YOLO 标签）没有 txt 可扫，必须从 COCO 的
    # images/annotations 生成 records，否则 audit_images / 重复 / 泄漏等
    # 逐图表会一直为空。
    if config.coco_ann is not None and not audit_yolo:
        try:
            if coco is None:
                coco = _load_coco(Path(config.coco_ann))
            records.extend(_scan_coco_images(config, coco, config.split, issues))
            if config.split not in audit_summary["splits_audited"]:
                audit_summary["splits_audited"].append(config.split)
        except Exception as exc:
            logger.warning("[audit] COCO 图片扫描失败: %s", exc)
            _add(issues, "ERROR", "-", "-", "coco_image_scan_failed", str(exc))

    # ---------------- 统计 ----------------
    stats = compute_statistics(records, class_names)
    stats_public = {k: v for k, v in stats.items() if not k.startswith("_")}
    audit_summary["statistics"] = stats_public

    # ---------------- 重复 / 泄漏 ----------------
    duplicates = check_duplicates(records, config, issues)

    # ---------------- COCO 侧 ----------------
    coco_stats: Optional[Dict[str, Any]] = None
    crosscheck_rows: List[Dict[str, Any]] = []
    if config.coco_ann is not None:
        try:
            if coco is None:
                coco = _load_coco(Path(config.coco_ann))
            coco_stats = audit_coco_annotation(coco, config, issues)
            audit_summary["coco"] = coco_stats
            coco_stats_path = out_dir / f"coco_audit_{config.task}_{config.split}.json"
            with open(coco_stats_path, "w", encoding="utf-8") as f:
                json.dump(coco_stats, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.warning("[audit] COCO 审计失败: %s", exc)
            _add(issues, "ERROR", "-", "-", "coco_audit_failed", str(exc))

    if config.coco_crosscheck is not None and records:
        try:
            coco_cc = _load_coco(Path(config.coco_crosscheck))
            crosscheck_rows = crosscheck_coco_yolo(coco_cc, records, config, issues)
            _write_csv(
                out_dir / f"coco_yolo_crosscheck_{config.task}_{config.split}.csv",
                crosscheck_rows,
                ["image", "split", "yolo_count", "coco_count", "delta", "note"],
            )
            audit_summary["coco_crosscheck"] = {
                "num_images": len(crosscheck_rows),
                "num_mismatch": sum(
                    1 for r in crosscheck_rows if r["note"] == "count_mismatch"
                ),
                "num_not_in_coco": sum(
                    1 for r in crosscheck_rows if r["note"] == "not_in_coco"
                ),
            }
        except Exception as exc:
            logger.warning("[audit] COCO 交叉校验失败: %s", exc)
            _add(issues, "ERROR", "-", "-", "coco_crosscheck_failed", str(exc))

    # ---------------- 写文件 ----------------
    issue_rows = [
        {
            "level": i.level,
            "split": i.split,
            "file": i.file,
            "line": i.line,
            "code": i.code,
            "message": i.message,
        }
        for i in issues
    ]
    _write_csv(
        out_dir / f"audit_issues_{config.task}_{config.split}.csv",
        issue_rows,
        ["level", "split", "file", "line", "code", "message"],
    )

    image_rows = [
        {
            "split": r.split,
            "filepath": str(r.image_path),
            "label_path": str(r.label_path) if r.label_path else "",
            "label_exists": int(r.label_exists),
            "label_empty": int(r.label_empty),
            "width": r.width,
            "height": r.height,
            "mode": r.mode,
            "exif_orientation": r.exif_orientation,
            "md5": r.md5,
            "dhash": f"{r.dhash:016x}" if r.dhash else "",
            "num_objects": len(r.objects),
            "class_counts": json.dumps(
                dict(Counter(o.label for o in r.objects)), ensure_ascii=False
            ),
        }
        for r in records
    ]
    _write_csv(
        out_dir / f"audit_images_{config.task}_{config.split}.csv",
        image_rows,
        ["split", "filepath", "label_path", "label_exists", "label_empty",
         "width", "height", "mode", "exif_orientation", "md5", "dhash",
         "num_objects", "class_counts"],
    )

    _write_csv(
        out_dir / f"duplicates_exact_{config.task}_{config.split}.csv",
        duplicates.get("exact_rows", []),
        ["md5", "count", "cross_split", "files"],
    )
    _write_csv(
        out_dir / f"duplicates_near_{config.task}_{config.split}.csv",
        duplicates.get("near_rows", []),
        ["a", "b", "a_split", "b_split", "a_path", "b_path", "hamming",
         "pixel_mad", "diff_ratio", "image_similar", "labels_match",
         "is_duplicate", "label_conflict", "cross_split"],
    )
    _write_csv(
        out_dir / f"cross_split_leakage_{config.task}_{config.split}.csv",
        duplicates.get("leakage_rows", []),
        ["type", "splits", "files", "detail"],
    )

    # 统计图
    plot_files: List[str] = []
    if config.audit_plots:
        plot_files = _plot_statistics(stats, out_dir, config.task, config.split)

    # summary（不含内部画图数组）
    audit_summary.update({
        "issue_counts_by_level": dict(Counter(i.level for i in issues)),
        "issue_counts_by_code": dict(Counter(i.code for i in issues)),
        "duplicates": {
            k: v for k, v in duplicates.items()
            if k not in ("exact_rows", "near_rows", "leakage_rows")
        },
        "plot_files": plot_files,
    })
    with open(
        out_dir / f"audit_summary_{config.task}_{config.split}.json",
        "w", encoding="utf-8",
    ) as f:
        json.dump(audit_summary, f, ensure_ascii=False, indent=2)

    # Markdown
    report_path = out_dir / f"audit_report_{config.task}_{config.split}.md"
    if config.write_markdown:
        write_markdown_report(
            report_path, config, stats, issues, duplicates,
            coco_stats, crosscheck_rows, plot_files,
        )
        audit_summary["report_path"] = str(report_path)

    # 控制台摘要
    level_counts = Counter(i.level for i in issues)
    logger.info("=" * 60)
    logger.info("静态数据审计完成")
    logger.info("  图片数        : %d", stats.get("num_images", 0))
    logger.info("  标注对象数    : %d", stats.get("num_objects", 0))
    logger.info("  问题 INFO/WARN/ERROR: %d / %d / %d",
                level_counts.get("INFO", 0),
                level_counts.get("WARN", 0),
                level_counts.get("ERROR", 0))
    logger.info("  精确重复组    : %d", duplicates.get("exact_groups", 0))
    logger.info("  近重复确认对  : %d", duplicates.get("near_duplicate_count", 0))
    logger.info("  跨 split 泄漏 : %d", len(duplicates.get("leakage_rows", [])))
    logger.info("  报告          : %s", report_path)
    logger.info("=" * 60)

    return audit_summary
