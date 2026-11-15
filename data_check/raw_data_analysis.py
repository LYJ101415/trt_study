#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/raw_data_analysis.py
===============================

原始数据集质量分析（不需要模型也能跑）：

1. **类别分布**：每个类别的实例数、出现图片数、面积统计、类别不平衡比
2. **逐图统计**：宽高、实例数、负样本、标签文件是否存在、标签问题
3. **FiftyOne Brain 嵌入 + 降维可视化**
   - 优先使用 ``fob.compute_visualization(..., method="umap")``
   - 本机没装 ``umap-learn`` 时自动回退到 ``pca``
   - 没有 torch/ultralytics 时，用离线手工特征（灰度缩略图 + RGB 直方图）
     作为嵌入，保证在没有 GPU/深度模型的环境也能跑通
4. **KMeans 聚类**：在嵌入空间聚类，把 ``cluster_id`` 写回样本
5. **mistakenness（疑似标注错误）**
   - 使用 ``fob.compute_mistakenness``，它内部会调用
     ``evaluate_detections`` 找预测与 GT 的匹配
   - 需要预测字段有 ``confidence``
   - 姿态任务因为 ``fo.Keypoint.confidence`` 是“每个点一个值”的 list，
     不满足 mistakenness 对标量 confidence 的要求，所以姿态用
     由关键点推导出的 **boxes 字段** 做 mistakenness

FiftyOne API 备注
-----------------
- ``compute_mistakenness`` 在 ``fiftyone.brain`` 下，不是 Dataset 方法。
- ``compute_embeddings`` 是 ``SampleCollection`` 的方法：
  ``dataset.compute_embeddings(model, ...)``；本机没有 torch，
  所以默认走离线特征。
- ``fob.compute_visualization`` 支持 ``embeddings=`` 传自定义嵌入。
- 没有 ``fob.load_visualization``；2D 点可以通过 ``points_field``
  直接写回样本字段，便于导出 CSV / 画图。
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
import fiftyone.brain as fob
from fiftyone import ViewField as F

try:
    from .config import TaskConfig, detect_torch_device, load_dataset_yaml
except ImportError:  # pragma: no cover
    from config import TaskConfig, detect_torch_device, load_dataset_yaml  # type: ignore


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 通用标签辅助函数
# ---------------------------------------------------------------------------

def get_label_objects(label_obj: Optional[fol.Label]) -> List[fol.Label]:
    """把 Detections / Polylines / Keypoints 统一成对象 list。"""
    if label_obj is None:
        return []
    if isinstance(label_obj, fol.Detections):
        return list(label_obj.detections)
    if isinstance(label_obj, fol.Polylines):
        return list(label_obj.polylines)
    if isinstance(label_obj, fol.Keypoints):
        return list(label_obj.keypoints)
    return []


def _finite_point(p: Sequence[float]) -> bool:
    return len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))


def object_bbox(obj: fol.Label) -> Optional[List[float]]:
    """返回对象的归一化 bbox ``[x, y, w, h]``。

    - Detection 直接用 ``bounding_box``
    - Polyline / Keypoint 从点集计算
    """
    if isinstance(obj, fol.Detection):
        bb = getattr(obj, "bounding_box", None)
        if bb is not None and len(bb) == 4:
            return [float(v) for v in bb]
        return None

    if isinstance(obj, fol.Polyline):
        xs: List[float] = []
        ys: List[float] = []
        for shape in (obj.points or []):
            for p in shape:
                if _finite_point(p):
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))
        if not xs:
            return None
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2 - x1, y2 - y1]

    if isinstance(obj, fol.Keypoint):
        xs = [float(p[0]) for p in (obj.points or []) if _finite_point(p)]
        ys = [float(p[1]) for p in (obj.points or []) if _finite_point(p)]
        if not xs:
            return None
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2 - x1, y2 - y1]

    return None


def _shoelace_area_px(
    points: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
) -> float:
    """归一化多边形 -> 像素面积（鞋带公式）。"""
    if len(points) < 3:
        return 0.0
    pts = [
        (float(p[0]) * img_w, float(p[1]) * img_h)
        for p in points
        if _finite_point(p)
    ]
    if len(pts) < 3:
        return 0.0
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def object_area_px(
    obj: fol.Label,
    img_w: int,
    img_h: int,
) -> float:
    """对象面积（像素²）。

    - Detection：bbox 面积
    - Polyline：多边形面积之和；退化时回退 bbox 面积
    - Keypoint：点集 bbox 面积
    """
    if img_w <= 0 or img_h <= 0:
        return 0.0

    if isinstance(obj, fol.Polyline):
        area = 0.0
        for shape in (obj.points or []):
            area += _shoelace_area_px(shape, img_w, img_h)
        if area > 0:
            return float(area)

    bb = object_bbox(obj)
    if bb is None:
        return 0.0
    return float(bb[2] * img_w * bb[3] * img_h)


def dominant_class(sample: fo.Sample, label_field: str) -> str:
    """一张图里实例数最多的类别；没有实例返回 ``negative``。"""
    objs = get_label_objects(sample[label_field])
    if not objs:
        return "negative"
    counts = Counter(getattr(o, "label", "unknown") for o in objs)
    return counts.most_common(1)[0][0]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _class_names(dataset: fo.Dataset, config: TaskConfig) -> List[str]:
    names = dataset.info.get("classes") or []
    if not names:
        try:
            names = load_dataset_yaml(config.dataset_yaml).get("names", [])
        except Exception:
            names = []
    return [str(n) for n in names]


# ---------------------------------------------------------------------------
# 2. 类别分布 + 逐图统计
# ---------------------------------------------------------------------------

def series_stats(values: Sequence[float], ndigits: int = 2) -> Dict[str, Any]:
    """对一组数值做最小/最大/均值/中位数/求和统计。

    空列表返回全 0，保证 CSV 列稳定、不会因为某类缺值而报错。
    """
    vals = [float(v) for v in values]
    if not vals:
        return {
            "n": 0, "sum": 0.0, "min": 0.0,
            "max": 0.0, "mean": 0.0, "median": 0.0,
        }
    return {
        "n": len(vals),
        "sum": round(sum(vals), ndigits),
        "min": round(min(vals), ndigits),
        "max": round(max(vals), ndigits),
        "mean": round(sum(vals) / len(vals), ndigits),
        "median": round(float(np.median(vals)), ndigits),
    }


def compute_class_distribution(
    view: fo.DatasetView,
    config: TaskConfig,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """统计类别分布、面积分布、逐图信息，并写 CSV / JSON。

    返回 summary dict，供终端打印和后续模块使用。
    """
    out_dir = config.ensure_dirs()
    class_names = list(class_names or [])

    class_counts: Counter = Counter()
    class_image_counts: Counter = Counter()
    class_areas: Dict[str, List[float]] = defaultdict(list)
    class_bbox_areas: Dict[str, List[float]] = defaultdict(list)
    class_aspects: Dict[str, List[float]] = defaultdict(list)

    image_rows: List[Dict[str, Any]] = []
    image_class_rows: List[Dict[str, Any]] = []
    num_images = 0
    num_objects = 0
    num_negative = 0
    widths: List[int] = []
    heights: List[int] = []
    objects_per_image: List[int] = []

    for sample in view.iter_samples(progress=False):
        num_images += 1
        label_obj = sample[config.label_field]
        objs = get_label_objects(label_obj)

        img_w = int(sample["image_width"] or 0) if sample["image_width"] is not None else 0
        img_h = int(sample["image_height"] or 0) if sample["image_height"] is not None else 0
        widths.append(img_w)
        heights.append(img_h)
        objects_per_image.append(len(objs))
        num_objects += len(objs)

        class_counts_sample: Counter = Counter()
        area_sample: Dict[str, List[float]] = defaultdict(list)
        bbox_area_sample: Dict[str, List[float]] = defaultdict(list)
        aspect_sample: Dict[str, List[float]] = defaultdict(list)
        for obj in objs:
            label = str(getattr(obj, "label", "unknown"))
            class_counts[label] += 1
            class_counts_sample[label] += 1
            area = object_area_px(obj, img_w, img_h)
            class_areas[label].append(area)
            area_sample[label].append(area)
            bb = object_bbox(obj)
            if bb is not None:
                bbox_area = bb[2] * img_w * bb[3] * img_h
                class_bbox_areas[label].append(bbox_area)
                bbox_area_sample[label].append(bbox_area)
                # 像素宽高比 w/h；避免除零
                w_px = bb[2] * img_w
                h_px = bb[3] * img_h
                if h_px > 0 and w_px > 0:
                    aspect = w_px / h_px
                    class_aspects[label].append(aspect)
                    aspect_sample[label].append(aspect)

        for label in class_counts_sample:
            class_image_counts[label] += 1

        is_negative = len(objs) == 0
        if is_negative:
            num_negative += 1

        # 逐图逐类统计：长表 CSV 的每一行，便于在 Excel 里按类别筛选/排序
        for label, n in class_counts_sample.items():
            area_stats = series_stats(area_sample.get(label, []), ndigits=2)
            bbox_stats = series_stats(bbox_area_sample.get(label, []), ndigits=2)
            aspect_stats = series_stats(aspect_sample.get(label, []), ndigits=4)
            image_class_rows.append(
                {
                    "split": config.split,
                    "image_id": str(sample.id),
                    "filepath": sample.filepath,
                    "width": img_w,
                    "height": img_h,
                    "class_name": label,
                    "count": int(n),
                    "area_sum_px": area_stats["sum"],
                    "area_min_px": area_stats["min"],
                    "area_max_px": area_stats["max"],
                    "area_mean_px": area_stats["mean"],
                    "area_median_px": area_stats["median"],
                    "bbox_area_min_px": bbox_stats["min"],
                    "bbox_area_max_px": bbox_stats["max"],
                    "bbox_area_mean_px": bbox_stats["mean"],
                    "bbox_area_median_px": bbox_stats["median"],
                    "aspect_min": aspect_stats["min"],
                    "aspect_max": aspect_stats["max"],
                    "aspect_mean": aspect_stats["mean"],
                    "aspect_median": aspect_stats["median"],
                }
            )

        image_rows.append(
            {
                "split": config.split,
                "image_id": str(sample.id),
                "filepath": sample.filepath,
                "width": img_w,
                "height": img_h,
                "num_objects": len(objs),
                "num_classes": len(class_counts_sample),
                "is_negative": int(is_negative),
                "label_file_exists": int(bool(sample["label_file_exists"]))
                if sample["label_file_exists"] is not None else 0,
                "label_error": sample["label_error"] or "",
                "class_counts": json.dumps(
                    dict(class_counts_sample), ensure_ascii=False
                ),
                # 每个类别一个嵌套统计，包含数量/最小/最大/均值/中位数
                "area_by_class_px": json.dumps(
                    {
                        k: series_stats(v, ndigits=2)
                        for k, v in area_sample.items()
                    },
                    ensure_ascii=False,
                ),
                "aspect_by_class": json.dumps(
                    {
                        k: series_stats(v, ndigits=4)
                        for k, v in aspect_sample.items()
                    },
                    ensure_ascii=False,
                ),
            }
        )

    # 类别表：YAML 里的类别 + 实际观察到的类别
    observed = set(class_counts)
    all_classes = list(dict.fromkeys(class_names + sorted(observed)))

    class_rows: List[Dict[str, Any]] = []
    positive_counts = []
    for label in all_classes:
        count = int(class_counts.get(label, 0))
        img_count = int(class_image_counts.get(label, 0))
        areas = class_areas.get(label, [])
        bbox_areas = class_bbox_areas.get(label, [])
        aspects = class_aspects.get(label, [])
        if count > 0:
            positive_counts.append(count)

        class_rows.append(
            {
                "split": config.split,
                "class_name": label,
                "object_count": count,
                "image_count": img_count,
                "image_ratio": round(img_count / num_images, 6) if num_images else 0.0,
                "avg_per_image": round(count / num_images, 4) if num_images else 0.0,
                "area_min_px": round(min(areas), 2) if areas else 0.0,
                "area_max_px": round(max(areas), 2) if areas else 0.0,
                "area_mean_px": round(sum(areas) / len(areas), 2) if areas else 0.0,
                "area_median_px": round(float(np.median(areas)), 2) if areas else 0.0,
                "bbox_area_mean_px": round(sum(bbox_areas) / len(bbox_areas), 2)
                if bbox_areas else 0.0,
                "aspect_min": round(min(aspects), 4) if aspects else 0.0,
                "aspect_max": round(max(aspects), 4) if aspects else 0.0,
                "aspect_mean": round(sum(aspects) / len(aspects), 4) if aspects else 0.0,
                "aspect_median": round(float(np.median(aspects)), 4) if aspects else 0.0,
            }
        )

    imbalance = (
        round(max(positive_counts) / min(positive_counts), 4)
        if len(positive_counts) >= 2 and min(positive_counts) > 0
        else None
    )

    summary = {
        "task": config.task,
        "split": config.split,
        "dataset": view.dataset_name if hasattr(view, "dataset_name") else "",
        "num_images": num_images,
        "num_objects": num_objects,
        "num_negative_images": num_negative,
        "num_classes": len(all_classes),
        "class_counts": dict(class_counts),
        "class_image_counts": dict(class_image_counts),
        "class_imbalance_ratio": imbalance,
        "image_width_min": min(widths) if widths else 0,
        "image_width_max": max(widths) if widths else 0,
        "image_height_min": min(heights) if heights else 0,
        "image_height_max": max(heights) if heights else 0,
        "objects_per_image_mean": round(
            sum(objects_per_image) / len(objects_per_image), 4
        ) if objects_per_image else 0.0,
        "objects_per_image_max": max(objects_per_image) if objects_per_image else 0,
    }

    # 写 CSV
    write_csv(
        out_dir / f"class_distribution_{config.task}_{config.split}.csv",
        class_rows,
        fieldnames=list(class_rows[0].keys()) if class_rows else [
            "split", "class_name", "object_count", "image_count",
            "image_ratio", "avg_per_image", "area_min_px", "area_max_px",
            "area_mean_px", "area_median_px", "bbox_area_mean_px",
            "aspect_min", "aspect_max", "aspect_mean", "aspect_median",
        ],
    )
    write_csv(
        out_dir / f"image_stats_{config.task}_{config.split}.csv",
        image_rows,
        fieldnames=list(image_rows[0].keys()) if image_rows else [
            "split", "image_id", "filepath", "width", "height",
            "num_objects", "num_classes", "is_negative",
            "label_file_exists", "label_error", "class_counts",
            "area_by_class_px", "aspect_by_class",
        ],
    )
    # 长表：一行 = 一张图里的一个类别。
    # image_stats 里 area_by_class_px/aspect_by_class 是 JSON，Excel 不方便筛选；
    # 这张表把每个类别的 min/max/mean/median 摊平成列，可以直接排序和筛选。
    write_csv(
        out_dir / f"image_class_stats_{config.task}_{config.split}.csv",
        image_class_rows,
        fieldnames=list(image_class_rows[0].keys()) if image_class_rows else [
            "split", "image_id", "filepath", "width", "height",
            "class_name", "count",
            "area_sum_px", "area_min_px", "area_max_px",
            "area_mean_px", "area_median_px",
            "bbox_area_min_px", "bbox_area_max_px",
            "bbox_area_mean_px", "bbox_area_median_px",
            "aspect_min", "aspect_max", "aspect_mean", "aspect_median",
        ],
    )
    with open(
        out_dir / f"dataset_summary_{config.task}_{config.split}.json",
        "w", encoding="utf-8",
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("类别分布统计完成：%d 张图 / %d 个实例", num_images, num_objects)
    return summary


# ---------------------------------------------------------------------------
# 3. 嵌入
# ---------------------------------------------------------------------------

def _offline_image_embedding(image_path: str) -> np.ndarray:
    """离线手工图像特征（不依赖 torch）。

    组成：
    - 32x32 灰度缩略图（1024 维），L2 归一化
    - RGB 三通道各 16 bin 直方图（48 维），L1 归一化

    这不是语义嵌入，只是没有深度模型时的稳定 fallback；
    真正做语义聚类时请安装 torch + ultralytics，并设置
    ``--embedding-model resnet18-imagenet-torch`` 之类的 zoo 模型。
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        logger.warning("无法读取图片，使用零向量: %s", image_path)
        return np.zeros(1024 + 48, dtype=np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255.0
    gray = gray.reshape(-1)
    norm = float(np.linalg.norm(gray))
    if norm > 0:
        gray = gray / norm

    hists = []
    for c in range(3):
        hist = cv2.calcHist([img], [c], None, [16], [0, 256]).flatten()
        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-8)
        hists.append(hist)

    return np.concatenate([gray] + hists, axis=0).astype(np.float32)


def compute_embeddings(
    view: fo.DatasetView,
    config: TaskConfig,
) -> Tuple[np.ndarray, str]:
    """计算样本嵌入。

    优先尝试 zoo 模型；失败（例如没有 torch）则回退到离线手工特征。

    Returns
    -------
    embeddings:
        ``(N, D)`` float32
    description:
        嵌入方式说明
    """
    n = len(view)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), "empty"

    # --- 设备探测（GPU 可用则提示，否则 CPU） ---
    embed_device, embed_backend = detect_torch_device(config.embedding_device)
    if embed_backend == "cuda":
        logger.info("检测到 CUDA GPU（%s），嵌入可用 GPU", embed_device)
    elif embed_backend == "mps":
        logger.info("检测到 Apple MPS，嵌入可用 GPU")
    else:
        logger.info("未检测到 GPU（或未安装 torch），嵌入使用 CPU")

    force_cpu = (
        str(getattr(config, "embedding_device", "") or "").strip().lower() == "cpu"
    )

    # --- 尝试 FiftyOne zoo 模型 ---
    if config.embedding_model and not force_cpu:
        try:
            import torch  # noqa: F401
            logger.info("尝试加载 zoo 嵌入模型: %s", config.embedding_model)
            model = fo.zoo.load_zoo_model(config.embedding_model)
            field = "_data_check_embeddings"
            view.compute_embeddings(
                model,
                embeddings_field=field,
                batch_size=config.batch_size,
                skip_failures=True,
                progress=False,
            )
            values = view.values(field)
            embs = np.asarray(values, dtype=np.float32)
            if embs.ndim == 2 and len(embs) == n:
                logger.info("zoo 嵌入完成: shape=%s", embs.shape)
                return embs, f"zoo:{config.embedding_model}"
            logger.warning("zoo 嵌入结果形状异常: %s，回退离线特征", embs.shape)
        except Exception as exc:
            logger.warning(
                "zoo 嵌入失败（可能缺少 torch/网络），回退离线特征: %s", exc
            )
    elif config.embedding_model and force_cpu:
        logger.info(
            "--embedding-device cpu：跳过 zoo torch 模型，使用离线 CPU 特征"
        )

    # --- 离线手工特征 ---
    logger.info("计算离线手工图像嵌入（32x32 灰度 + RGB 直方图）...")
    embs_list: List[np.ndarray] = []
    for i, sample in enumerate(view.iter_samples(progress=False), 1):
        embs_list.append(_offline_image_embedding(sample.filepath))
        if i % 300 == 0 or i == n:
            logger.info("  嵌入进度 %d / %d", i, n)

    embs = np.stack(embs_list, axis=0)
    logger.info("离线嵌入完成: shape=%s", embs.shape)
    return embs, "offline:32x32-gray+rgb-hist"


# ---------------------------------------------------------------------------
# 4. UMAP / PCA / TSNE 可视化
# ---------------------------------------------------------------------------

def _write_points_csv(
    view: fo.DatasetView,
    points: np.ndarray,
    config: TaskConfig,
    method: str,
) -> Path:
    out_dir = config.ensure_dirs()
    path = out_dir / f"embedding_points_{config.task}_{config.split}_{method}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_id", "filepath", "x", "y", "dominant_class", "num_objects"]
        )
        for sample, xy in zip(view.iter_samples(progress=False), points):
            objs = get_label_objects(sample[config.label_field])
            writer.writerow(
                [
                    str(sample.id),
                    sample.filepath,
                    round(float(xy[0]), 6),
                    round(float(xy[1]), 6),
                    dominant_class(sample, config.label_field),
                    len(objs),
                ]
            )
    return path


def compute_visualization(
    view: fo.DatasetView,
    config: TaskConfig,
    embeddings: np.ndarray,
) -> Tuple[Optional[np.ndarray], str, Optional[str], str]:
    """用 FiftyOne Brain 做 2D 降维，并尽量把点写回样本字段。

    Returns
    -------
    points:
        ``(N, 2)`` 或 ``None``
    method:
        实际使用的方法（umap / pca / pca-manual）
    brain_key:
        FiftyOne Brain 的 key；手动 PCA 时为 None
    points_field:
        2D 点写回的字段名
    """
    n = len(embeddings)
    if n < 2:
        logger.warning("样本数 < 2，跳过降维可视化")
        return None, "none", None, config.viz_points_field

    points_field = config.viz_points_field
    requested = str(config.visualization_method).lower().strip()
    if requested not in ("umap", "pca", "tsne"):
        logger.warning("未知 visualization_method=%s，回退 pca", requested)
        requested = "pca"

    methods: List[str] = [requested]
    if requested == "umap":
        methods.append("pca")
    elif requested == "tsne":
        methods.append("pca")
    # 去重
    methods = list(dict.fromkeys(methods))

    last_error: Optional[Exception] = None
    for method in methods:
        try:
            brain_key = f"{config.task}_{config.split}_{method}"
            logger.info("Brain 降维: method=%s, key=%s", method, brain_key)
            results = fob.compute_visualization(
                view,
                embeddings=embeddings,
                method=method,
                brain_key=brain_key,
                points_field=points_field,
                create_index=False,
            )
            pts = getattr(results, "points", None)
            if pts is None:
                pts = np.asarray(view.values(points_field), dtype=np.float32)
            pts = np.asarray(pts, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[1] >= 2 and len(pts) == n:
                pts = pts[:, :2]
                _write_points_csv(view, pts, config, method)
                logger.info("Brain 降维成功: method=%s, shape=%s", method, pts.shape)
                return pts, method, brain_key, points_field
            logger.warning("Brain 返回点形状异常: %s", pts.shape)
        except Exception as exc:
            last_error = exc
            logger.warning("Brain 降维 method=%s 失败: %s", method, exc)

    # --- 最后兜底：sklearn PCA ---
    logger.warning("FiftyOne Brain 降维不可用，使用 sklearn PCA 兜底: %s", last_error)
    try:
        from sklearn.decomposition import PCA
        pts = PCA(n_components=2, random_state=42).fit_transform(embeddings)
        pts = np.asarray(pts, dtype=np.float32)
        view.set_values(points_field, pts.tolist())
        _write_points_csv(view, pts, config, "pca-manual")
        logger.info("sklearn PCA 兜底成功: shape=%s", pts.shape)
        return pts, "pca-manual", None, points_field
    except Exception as exc:
        logger.error("PCA 兜底也失败: %s", exc)
        return None, "none", None, points_field


def _plot_scatter(
    view: fo.DatasetView,
    points: np.ndarray,
    config: TaskConfig,
    color_field: str,
    title: str,
    filename: str,
) -> Optional[Path]:
    """用 matplotlib 画 2D 散点图；失败不影响主流程。"""
    if not config.plot_embeddings or points is None or len(points) == 0:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        values: List[str] = []
        for sample in view.iter_samples(progress=False):
            if color_field == "cluster_id":
                v = sample[config.cluster_field]
                values.append(f"cluster_{v}" if v is not None else "unknown")
            else:
                values.append(dominant_class(sample, config.label_field))

        # 类别太多时只画前 12 个，其余归为 other
        counts = Counter(values)
        top = [k for k, _ in counts.most_common(12)]
        values = [v if v in top else "other" for v in values]
        labels = sorted(set(values))
        color_map = {
            lab: cm.tab20(i / max(1, len(labels) - 1))
            for i, lab in enumerate(labels)
        }

        fig, ax = plt.subplots(figsize=(10, 8), dpi=140)
        for lab in labels:
            mask = np.array([v == lab for v in values])
            if not mask.any():
                continue
            ax.scatter(
                points[mask, 0], points[mask, 1],
                s=8, alpha=0.65, label=f"{lab} ({int(mask.sum())})",
                c=[color_map[lab]],
            )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("dim 1")
        ax.set_ylabel("dim 2")
        if len(labels) <= 16:
            ax.legend(fontsize=7, markerscale=1.5, loc="best")
        fig.tight_layout()
        out = config.run_dir / filename
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        logger.info("散点图已保存: %s", out)
        return out
    except Exception as exc:
        logger.warning("绘制散点图失败: %s", exc)
        return None


# ---------------------------------------------------------------------------
# 5. KMeans 聚类
# ---------------------------------------------------------------------------

def cluster_embeddings(
    view: fo.DatasetView,
    config: TaskConfig,
    embeddings: np.ndarray,
    points: Optional[np.ndarray] = None,
    viz_method: str = "pca",
) -> Optional[np.ndarray]:
    """在嵌入空间做 KMeans，把 ``cluster_id`` 写回样本。

    同时输出每个 cluster 的类别组成 CSV，并画 cluster 散点图。
    """
    n = len(embeddings)
    if n < 2:
        logger.warning("样本数 < 2，跳过 KMeans 聚类")
        return None

    k = max(2, min(int(config.num_clusters), n))
    try:
        from sklearn.cluster import KMeans
        logger.info("KMeans 聚类: n_clusters=%d", k)
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(embeddings)
    except Exception as exc:
        logger.warning("KMeans 聚类失败: %s", exc)
        return None

    labels = np.asarray(labels, dtype=int)
    view.set_values(config.cluster_field, labels.tolist())

    # 写 cluster 组成 CSV
    cluster_class_counts: Dict[int, Counter] = defaultdict(Counter)
    cluster_files: Dict[int, List[str]] = defaultdict(list)
    for sample, lab in zip(view.iter_samples(progress=False), labels):
        lab = int(lab)
        cluster_class_counts[lab][dominant_class(sample, config.label_field)] += 1
        if len(cluster_files[lab]) < 5:
            cluster_files[lab].append(sample.filepath)

    rows: List[Dict[str, Any]] = []
    for lab in sorted(cluster_class_counts):
        counts = cluster_class_counts[lab]
        rows.append(
            {
                "split": config.split,
                "cluster_id": lab,
                "num_samples": int(sum(counts.values())),
                "dominant_class": counts.most_common(1)[0][0],
                "class_counts": json.dumps(dict(counts), ensure_ascii=False),
                "example_files": json.dumps(cluster_files[lab], ensure_ascii=False),
            }
        )

    write_csv(
        config.run_dir / f"clusters_{config.task}_{config.split}.csv",
        rows,
        fieldnames=[
            "split", "cluster_id", "num_samples", "dominant_class",
            "class_counts", "example_files",
        ],
    )

    if points is not None:
        _plot_scatter(
            view,
            points,
            config,
            color_field="cluster_id",
            title=f"KMeans clusters ({config.task}/{config.split})",
            filename=f"embedding_clusters_{config.task}_{config.split}_{viz_method}.png",
        )

    logger.info("KMeans 聚类完成: %d 个 cluster", k)
    return labels


# ---------------------------------------------------------------------------
# 6. mistakenness
# ---------------------------------------------------------------------------

def run_mistakenness(
    view: fo.DatasetView,
    dataset: fo.Dataset,
    config: TaskConfig,
) -> Optional[Dict[str, fo.DatasetView]]:
    """用 FiftyOne Brain 计算疑似标注错误。

    对 detect / segment 直接对主标签字段跑；对 pose 用 boxes 字段跑，
    因为 ``fo.Keypoint.confidence`` 是 per-keypoint list，mistakenness
    需要标量 confidence。
    """
    if config.task == "pose":
        pred_field = config.pred_boxes_field
        gt_field = config.gt_boxes_field
    else:
        pred_field = config.pred_field
        gt_field = config.label_field

    schema = view.get_field_schema()
    if pred_field not in schema or gt_field not in schema:
        logger.warning(
            "缺少字段 %s / %s，跳过 mistakenness", pred_field, gt_field
        )
        return None

    pred_view = view.match(F(pred_field) != None)  # noqa: E711
    if len(pred_view) == 0:
        logger.warning("没有预测结果，跳过 mistakenness")
        return None

    # mistakenness 要求每个预测对象都有标量 confidence
    for sample in pred_view.iter_samples(progress=False):
        for obj in get_label_objects(sample[pred_field]):
            if getattr(obj, "confidence", None) is None:
                logger.warning(
                    "预测对象缺少 confidence，跳过 mistakenness（sample=%s）",
                    sample.id,
                )
                return None

    try:
        logger.info(
            "计算 mistakenness: pred=%s, gt=%s（会内部调用 evaluate_detections）",
            pred_field, gt_field,
        )
        fob.compute_mistakenness(
            pred_view,
            pred_field,
            gt_field,
            mistakenness_field="mistakenness",
            missing_field="possible_missing",
            spurious_field="possible_spurious",
            use_logits=False,
            copy_missing=False,
            progress=False,
        )
    except Exception as exc:
        logger.warning("mistakenness 计算失败: %s", exc)
        return None

    # 保存视图
    views: Dict[str, fo.DatasetView] = {}
    view_specs = {
        f"mist_{config.task}_{config.split}": pred_view.sort_by(
            "mistakenness", reverse=True
        ),
        f"missing_{config.task}_{config.split}": pred_view.match(
            F("possible_missing") > 0
        ),
        f"spurious_{config.task}_{config.split}": pred_view.match(
            F("possible_spurious") > 0
        ),
    }
    for name, v in view_specs.items():
        try:
            dataset.save_view(name, v, overwrite=True)
            views[name] = v
            logger.info("保存视图: %s (%d 个样本)", name, len(v))
        except Exception as exc:
            logger.warning("保存视图 %s 失败: %s", name, exc)

    # 写 CSV
    out_dir = config.ensure_dirs()
    path = out_dir / f"mistakenness_{config.task}_{config.split}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_id", "filepath", "mistakenness",
             "possible_missing", "possible_spurious"]
        )
        for sample in pred_view.iter_samples(progress=False):
            writer.writerow(
                [
                    str(sample.id),
                    sample.filepath,
                    round(_safe_float(sample["mistakenness"]), 6),
                    int(sample["possible_missing"] or 0)
                    if sample["possible_missing"] is not None else 0,
                    int(sample["possible_spurious"] or 0)
                    if sample["possible_spurious"] is not None else 0,
                ]
            )

    logger.info("mistakenness 完成，CSV: %s", path)
    return views


# ---------------------------------------------------------------------------
# 7. 顶层入口
# ---------------------------------------------------------------------------

def run_raw_analysis(
    view: fo.DatasetView,
    dataset: fo.Dataset,
    config: TaskConfig,
) -> Dict[str, Any]:
    """执行完整的原始数据质量分析。"""
    logger.info("=" * 60)
    logger.info("开始原始数据集质量分析: task=%s, split=%s", config.task, config.split)
    logger.info("=" * 60)

    class_names = _class_names(dataset, config)
    summary = compute_class_distribution(view, config, class_names=class_names)

    # 控制台摘要
    logger.info("图片数        : %d", summary["num_images"])
    logger.info("实例数        : %d", summary["num_objects"])
    logger.info("负样本数      : %d", summary["num_negative_images"])
    logger.info("类别分布      : %s", summary["class_counts"])
    logger.info("类别不平衡比  : %s", summary["class_imbalance_ratio"])
    logger.info("每图实例数    : mean=%.2f, max=%d",
                summary["objects_per_image_mean"],
                summary["objects_per_image_max"])

    if config.compute_embeddings:
        try:
            embs, desc = compute_embeddings(view, config)
            logger.info("嵌入方式      : %s", desc)
            points, viz_method, brain_key, points_field = compute_visualization(
                view, config, embs
            )
            if points is not None:
                _plot_scatter(
                    view,
                    points,
                    config,
                    color_field="class",
                    title=(
                        f"Image embedding ({config.task}/{config.split}, "
                        f"{viz_method})"
                    ),
                    filename=(
                        f"embedding_classes_{config.task}_{config.split}_"
                        f"{viz_method}.png"
                    ),
                )
                cluster_embeddings(
                    view, config, embs, points=points, viz_method=viz_method
                )
                summary["embedding_method"] = viz_method
                summary["embedding_brain_key"] = brain_key
                summary["embedding_points_field"] = points_field
        except Exception as exc:
            logger.warning("嵌入/可视化流程失败（不影响其它分析）: %s", exc)

    if config.compute_mistakenness:
        try:
            run_mistakenness(view, dataset, config)
        except Exception as exc:
            logger.warning("mistakenness 流程失败（不影响其它分析）: %s", exc)

    # 把 summary 补回 JSON
    with open(
        config.run_dir / f"dataset_summary_{config.task}_{config.split}.json",
        "w", encoding="utf-8",
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("原始数据质量分析完成，输出目录: %s", config.run_dir)
    return summary


# ---------------------------------------------------------------------------
# 8. CSV 小工具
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
