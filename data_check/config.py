#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/config.py
====================

本文件是整个 data_check 子项目的**唯一配置入口**，集中管理：

- 任务类型：``detect`` / ``segment`` / ``pose``
- YOLOv8 数据集 YAML、类别名、kpt_shape
- 模型权重、置信度 / IoU 阈值、评估 key
- FiftyOne 数据集名、字段名、保存视图前缀
- 输出目录、App 端口、日志级别
- Brain 嵌入 / 可视化 / 聚类 / mistakenness 参数

设计原则
--------
1. **不改动原项目**：所有新增字段都写入独立的 FiftyOne 数据集
   （默认 ``deeppcb_<task>_datacheck``），不会碰现有的 ``deeppcb_yolo``。
2. **所有路径都解析成 ``pathlib.Path``**，兼容 Windows 反斜杠。
3. **YAML 中的 ``names`` 既支持 list 也支持 dict**（Ultralytics 两种都允许）。
4. **默认值只是“能跑起来”的样例**；segment / pose 数据集请通过
   ``--dataset-yaml``、``--dataset-name`` 覆盖。

FiftyOne 版本说明
------------------
本项目按 FiftyOne 1.22.x 的 API 编写并验证：

- 检测 / 实例分割 / 姿态统一使用 ``Dataset.evaluate_detections(...)``。
- 实例分割的 GT / 预测存为 ``fo.Polylines(filled=True)``，FiftyOne 内部
  用 **多边形几何 IoU**（等价于二值 mask IoU）计算匹配，需要 ``shapely``。
- 姿态的 GT / 预测存为 ``fo.Keypoints``，FiftyOne 原生按 **COCO OKS**
  计算相似度；**1.22.x 没有** ``evaluate_keypoints`` 这个 API。
- 语义分割才使用 ``Dataset.evaluate_segmentations(...)``，它要求
  ``fo.Segmentation`` 字段（每个像素是类别 id），不是 YOLO 的实例多边形。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


# ---------------------------------------------------------------------------
# 1. 项目路径常量
# ---------------------------------------------------------------------------

# config.py 所在目录：.../fiftyone_file/data_check
DATA_CHECK_DIR = Path(__file__).resolve().parent

# .../fiftyone_file
FIFTYONE_FILE_DIR = DATA_CHECK_DIR.parent

# .../CV_yolov8
CV_YOLOV8_DIR = FIFTYONE_FILE_DIR.parent

# 默认数据集 YAML（DeepPCB 目标检测）
# 注意：该 YAML 里的 ``path`` 写的是 D:/CV_yolov8/...，本机实际路径不同；
# data_loader 会自动回退到 YAML 所在目录，见 resolve_dataset_root()。
DEFAULT_DATASET_YAML = Path("/root/autodl-tmp/my_mini_yolo/my_mini_yolo.yaml")

# 默认输出根目录：.../fiftyone_file/data_check/outputs
DEFAULT_OUTPUT_ROOT = DATA_CHECK_DIR / "outputs"

# 支持的任务类型
TASK_CHOICES: Tuple[str, ...] = ("detect", "segment", "pose")

# 官方 COCO 17 关键点的 OKS sigma
# 来源：https://cocodataset.org/#keypoints-eval
COCO_KEYPOINT_SIGMAS: Tuple[float, ...] = (
    0.026,
    0.025,
    0.025,
    0.035,
    0.035,
    0.079,
    0.079,
    0.072,
    0.072,
    0.062,
    0.062,
    0.107,
    0.107,
    0.087,
    0.087,
    0.089,
    0.089,
)


# ---------------------------------------------------------------------------
# 1.5 计算设备探测（GPU / CPU 自动回退）
# ---------------------------------------------------------------------------

def detect_torch_device(requested: Optional[str] = None) -> Tuple[str, str]:
    """解析 torch 计算设备，返回 ``(device, backend)``。

    ``backend`` 是 ``cuda`` / ``mps`` / ``cpu`` 之一，用于日志与分支判断；
    ``device`` 是可直接传给 torch / Ultralytics 的字符串（如 ``cuda:0``）。

    解析规则
    --------
    - ``None`` / ``""`` / ``"auto"`` / ``"none"``：自动探测 cuda -> mps -> cpu
    - ``"cpu"``：强制 CPU
    - ``"cuda"`` / ``"cuda:0"`` / ``"0"``：CUDA
    - ``"mps"``：Apple Metal

    未安装 torch，或 torch 检测不到可用 GPU 时，回退到 CPU。
    """
    req = (requested or "").strip().lower()
    if req in ("", "auto", "none"):
        req = "auto"

    try:
        import torch
    except Exception:
        return "cpu", "cpu"

    if req == "auto":
        try:
            if torch.cuda.is_available():
                return "cuda:0", "cuda"
        except Exception:
            pass
        try:
            if torch.backends.mps.is_available():
                return "mps", "mps"
        except Exception:
            pass
        return "cpu", "cpu"

    if req == "cpu":
        return "cpu", "cpu"
    if req == "mps":
        return "mps", "mps"
    if req.startswith("cuda"):
        return (req if ":" in req else "cuda:0"), "cuda"
    if req.isdigit():
        return f"cuda:{req}", "cuda"

    backend = "cuda" if "cuda" in req else ("mps" if "mps" in req else "cpu")
    return req, backend


def describe_device(requested: Optional[str] = None) -> str:
    """返回一行可读的设备描述（用于日志 / 终端提示）。

    例如 ``cuda:0 (NVIDIA GeForce RTX 3080 Ti)`` 或 ``cpu``。
    """
    device, backend = detect_torch_device(requested)
    if backend == "cuda":
        try:
            import torch
            name = torch.cuda.get_device_name(0)
            return f"{device} ({name})"
        except Exception:
            return device
    return device


# ---------------------------------------------------------------------------
# 2. YAML 读取与规范化
# ---------------------------------------------------------------------------

def load_dataset_yaml(yaml_path: os.PathLike | str) -> Dict[str, Any]:
    """读取 Ultralytics 数据集 YAML，并做统一规范化。

    返回的 dict 至少包含：

    - ``names``: ``List[str]``，按 class id 排列
    - ``nc``: 类别数
    - ``kpt_shape``: ``(K, dims)`` 或 ``None``（仅在 pose 数据集里有）
    - ``path`` / ``train`` / ``val`` / ``test``: 保持原值，由 data_loader 解析

    兼容写法
    --------
    ``names`` 可能是::

        names: ['open', 'short', ...]

    也可能是::

        names:
          0: open
          1: short
    """
    yaml_path = Path(yaml_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"数据集 YAML 不存在: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8", errors="replace") as f:
        data = yaml.safe_load(f) or {}

    names = data.get("names", [])
    if isinstance(names, dict):
        # YAML 的 key 可能是 int 或 str，统一按数字排序
        try:
            names = [names[k] for k in sorted(names, key=lambda x: int(x))]
        except Exception:
            names = list(names.values())
    names = [str(n) for n in names]
    data["names"] = names

    try:
        data["nc"] = int(data.get("nc", len(names)))
    except Exception:
        data["nc"] = len(names)

    kpt_shape = data.get("kpt_shape")
    if kpt_shape is not None:
        try:
            data["kpt_shape"] = tuple(int(v) for v in kpt_shape)
        except Exception:
            data["kpt_shape"] = None
    else:
        data["kpt_shape"] = None

    return data


def parse_keypoint_sigmas(value: Optional[str | Sequence[float]]) -> Optional[List[float]]:
    """解析命令行传入的 keypoint sigmas。

    支持：

    - ``None`` / 空字符串 -> ``None``（FiftyOne 使用默认 sigma=1.0）
    - ``"coco17"`` -> 官方 COCO 17 点 sigma
    - ``"0.026,0.025,..."`` -> 逗号分隔的 float 列表
    - ``[0.1, 0.1, ...]`` -> 原样返回
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]

    text = str(value).strip()
    if not text:
        return None
    if text.lower() in ("coco", "coco17", "coco-17"):
        return list(COCO_KEYPOINT_SIGMAS)
    try:
        return [float(v.strip()) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise ValueError(
            f"无法解析 keypoint sigmas: {value!r}，"
            "请传 'coco17' 或逗号分隔的浮点数"
        ) from exc


# ---------------------------------------------------------------------------
# 3. 任务配置
# ---------------------------------------------------------------------------

@dataclass
class TaskConfig:
    """一次 data_check 运行的完整配置。

    所有字段都有默认值，便于在 Python 里直接::

        cfg = TaskConfig(task="detect", split="val")
        cfg.ensure_dirs()

    也可以由 ``main.py`` 从命令行覆盖。
    """

    # -------------------- 任务与数据 --------------------
    task: str = "detect"
    dataset_yaml: Path = DEFAULT_DATASET_YAML
    dataset_name: Optional[str] = None
    split: str = "val"

    # -------------------- 模型 / 预测 --------------------
    # .pt 模型走 Ultralytics；.onnx 也交给 Ultralytics（需要 ultralytics+torch）
    model_path: Optional[Path] = None
    # 如果不跑模型，也可以直接加载 COCO 预测 JSON（特别是已有 ONNX 流程）
    predictions_json: Optional[Path] = None
    eval_only: bool = False

    # -------------------- COCO GT / 交叉校验 --------------------
    # 直接以 COCO 标注作为 GT（不经过 YOLO 转换），detect/segment/pose 都支持。
    coco_ann: Optional[Path] = None
    # COCO 图片目录。不传时按 image.file_name 相对 annotation 所在目录推导。
    coco_images: Optional[Path] = None
    # COCO 的 iscrowd=1 是否纳入统计（默认跳过，和官方评估更接近）
    coco_include_crowd: bool = False
    # pose: 是否跳过 num_keypoints=0 的 GT（COCOeval 通常会忽略它们）
    coco_skip_zero_keypoints: bool = False
    # 用 COCO JSON 与当前 YOLO 标签做对账（只统计 bbox/类别，不替代 GT）
    coco_crosscheck: Optional[Path] = None

    imgsz: int = 640
    batch_size: int = 16
    device: str = "auto"          # "auto" / "cpu" / "0" / "cuda:0"
    max_det: int = 300
    conf_threshold: float = 0.25
    iou_threshold: float = 0.5

    # -------------------- 字段名 --------------------
    # 目标检测/实例分割/姿态的主标签字段
    label_field: str = "ground_truth"
    pred_field: str = "predictions"

    # 实例分割/姿态额外保存“由多边形/关键点推导出的框”，
    # 便于在 App 中看框、做 mistakenness、做定位误差分析。
    gt_boxes_field: str = "ground_truth_boxes"
    pred_boxes_field: str = "predictions_boxes"

    # 语义分割（可选）字段
    semantic_gt_field: str = "ground_truth_semantic"
    semantic_pred_field: str = "predictions_semantic"
    semantic_eval: bool = False

    # 评估 key：FiftyOne 会写入 sample.<eval_key>_tp/fp/fn
    # 以及每个对象上的 object.<eval_key> / <eval_key>_id / <eval_key>_iou
    eval_key: str = "eval"

    # 姿态 OKS
    keypoint_sigmas: Optional[List[float]] = None
    keypoint_conf_threshold: float = 0.0

    # -------------------- 误差分析 --------------------
    # FP 细分类阈值
    loc_iou_threshold: float = 0.1
    # FN 小目标阈值（像素面积）
    small_area_px: float = 1024.0

    # -------------------- Brain / 可视化 --------------------
    compute_embeddings: bool = True
    visualization_method: str = "umap"   # umap / pca / tsne；没有 umap 会自动回退
    embedding_model: Optional[str] = None  # 例如 "resnet18-imagenet-torch"
    embedding_device: str = "auto"  # 嵌入设备：auto / cpu / cuda:0 / 0 / mps
    num_clusters: int = 20
    compute_mistakenness: bool = True
    viz_points_field: str = "viz_points"
    cluster_field: str = "cluster_id"

    # -------------------- 静态数据审计 / 重复检查 --------------------
    # 对应原 check_dataset.py 的能力：格式、孤立标注、坏图、EXIF、
    # 精确重复、dHash 近重复、跨 split 泄漏、标注冲突、统计图、Markdown。
    audit_enabled: bool = True
    audit_all_splits: bool = False
    near_dup: bool = True
    near_dup_max_pairs: int = 500
    near_dup_hamming: int = 6
    near_dup_mad: float = 8.0
    near_dup_diff_ratio: float = 0.003
    audit_plots: bool = True
    write_markdown: bool = True

    # 调试用：每个 split 最多处理 N 张图；0 表示不限制。
    limit: int = 0

    # -------------------- 导出 --------------------
    export_format: Optional[str] = None   # "yolo" / "coco"
    export_dir: Optional[Path] = None
    export_split: Optional[str] = None
    export_copy_images: bool = True

    # -------------------- 输出 / App --------------------
    output_dir: Path = DEFAULT_OUTPUT_ROOT
    run_name: Optional[str] = None
    app_port: int = 5151
    launch_app: bool = True
    plot_embeddings: bool = True

    # -------------------- 数据加载鲁棒性 --------------------
    overwrite_dataset: bool = False
    # 默认复用已有 split 样本（保留 predictions / eval / embeddings 等字段）。
    # 只有显式 --reload 才重新解析 YOLO 标签并替换该 split；--overwrite 删除整个数据集。
    reload_dataset: bool = False
    allow_existing_dataset: bool = False
    skip_corrupt_images: bool = True
    allow_missing_labels: bool = True

    # -------------------- 评估 --------------------
    compute_map: bool = True

    # -------------------- 日志 --------------------
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    # 派生属性
    # ------------------------------------------------------------------
    @property
    def resolved_dataset_name(self) -> str:
        """FiftyOne 数据集名。

        默认使用 ``deeppcb_<task>_datacheck``，与原有 ``deeppcb_yolo``
        完全隔离，避免误删/误改原分析结果。
        """
        if self.dataset_name:
            return str(self.dataset_name)
        return f"deeppcb_{self.task}_datacheck"

    @property
    def run_dir(self) -> Path:
        """本次运行的输出目录：``outputs/<dataset>_<split>``。"""
        name = self.run_name or f"{self.resolved_dataset_name}_{self.split}"
        return Path(self.output_dir) / name

    def ensure_dirs(self) -> Path:
        """创建输出目录并返回。"""
        path = self.run_dir
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    def validate(self) -> None:
        """在真正开始跑数据前做一次快速校验。"""
        self.task = str(self.task).lower().strip()
        if self.task not in TASK_CHOICES:
            raise ValueError(
                f"task 必须是 {TASK_CHOICES} 之一，收到: {self.task!r}"
            )

        # 使用 COCO GT 时，不再强制要求 YOLO YAML。
        if self.coco_ann is not None:
            self.coco_ann = Path(self.coco_ann)
            if not self.coco_ann.is_file():
                raise FileNotFoundError(f"COCO annotation 不存在: {self.coco_ann}")
            if self.coco_images is not None:
                self.coco_images = Path(self.coco_images)
                if not self.coco_images.is_dir():
                    raise FileNotFoundError(
                        f"COCO 图片目录不存在: {self.coco_images}"
                    )
        else:
            self.dataset_yaml = Path(self.dataset_yaml)
            if not self.dataset_yaml.is_file():
                raise FileNotFoundError(f"数据集 YAML 不存在: {self.dataset_yaml}")

        if self.coco_crosscheck is not None:
            self.coco_crosscheck = Path(self.coco_crosscheck)
            if not self.coco_crosscheck.is_file():
                raise FileNotFoundError(
                    f"COCO 交叉校验文件不存在: {self.coco_crosscheck}"
                )

        if self.export_format is not None:
            fmt = str(self.export_format).lower().strip()
            if fmt not in ("yolo", "coco"):
                raise ValueError("export_format 只能是 'yolo' 或 'coco'")
            self.export_format = fmt
            if self.export_dir is None:
                raise ValueError("--export 必须同时指定 --export-dir")
            self.export_dir = Path(self.export_dir)
            self.export_dir.mkdir(parents=True, exist_ok=True)

        if self.model_path is not None:
            self.model_path = Path(self.model_path)
            if not self.model_path.is_file():
                raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        if self.predictions_json is not None:
            self.predictions_json = Path(self.predictions_json)
            if not self.predictions_json.is_file():
                raise FileNotFoundError(
                    f"预测 JSON 不存在: {self.predictions_json}"
                )

        if self.task == "pose" and self.keypoint_sigmas is not None:
            # 长度校验放到 data_loader 读到 kpt_shape 之后做，
            # 这里只校验元素是正数。
            if any(s <= 0 for s in self.keypoint_sigmas):
                raise ValueError("keypoint_sigmas 必须全部为正数")

        self.output_dir = Path(self.output_dir)
        self.ensure_dirs()


# ---------------------------------------------------------------------------
# 4. 默认配置工厂
# ---------------------------------------------------------------------------

def default_config(task: str = "detect") -> TaskConfig:
    """返回一个带项目默认路径的配置。

    segment / pose 的默认 YAML 仍然是 DeepPCB；如果该 YAML 的标签行
    不是对应格式，data_loader 会给出明确错误，提示你传自己的 YAML。
    """
    task = str(task).lower().strip()
    if task not in TASK_CHOICES:
        raise ValueError(f"task 必须是 {TASK_CHOICES} 之一")

    cfg = TaskConfig(task=task, dataset_yaml=DEFAULT_DATASET_YAML)
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# 5. 日志
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(
    level: str = "INFO",
    log_file: Optional[os.PathLike | str] = None,
) -> logging.Logger:
    """配置根 logger，同时输出到终端和（可选）文件。

    注意：FiftyOne 自己的进度条/日志比较多，这里把 ``fiftyone`` 和
    ``pymongo`` 的级别压到 WARNING，避免终端被刷屏。
    """
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric)

    # 避免重复添加 handler（多次调用 setup_logging 时）
    for h in list(root.handlers):
        if getattr(h, "_data_check_handler", False):
            root.removeHandler(h)
            h.close()

    fmt = logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    stream._data_check_handler = True  # type: ignore[attr-defined]
    root.addHandler(stream)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        fh._data_check_handler = True  # type: ignore[attr-defined]
        root.addHandler(fh)

    # 降低第三方库噪音
    logging.getLogger("fiftyone").setLevel(logging.WARNING)
    logging.getLogger("pymongo").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    return logging.getLogger("data_check")
