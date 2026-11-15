#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check
==========

YOLOv8 数据集质量分析与模型误检/漏检分析工具包（FiftyOne 1.22.x）。

模块
----
- :mod:`config`               配置、路径、日志
- :mod:`data_loader`          YOLO detect / segment / pose -> FiftyOne
- :mod:`raw_data_analysis`    类别分布、嵌入/UMAP、聚类、mistakenness
- :mod:`model_inference_eval` Ultralytics 推理 / COCO 预测加载 / 评估
- :mod:`error_analysis`       FP/FN 统计、视图、App
- :mod:`main`                 命令行入口

快速开始
--------
.. code-block:: bash

    python data_check/main.py --task detect --split val --no-launch
"""

from __future__ import annotations

__version__ = "1.0.0"

# 这里只导出轻量、常用的函数；`main` 不在这里导入，避免循环依赖。
from .config import (  # noqa: F401
    COCO_KEYPOINT_SIGMAS,
    DEFAULT_DATASET_YAML,
    DEFAULT_OUTPUT_ROOT,
    TASK_CHOICES,
    TaskConfig,
    default_config,
    load_dataset_yaml,
    parse_keypoint_sigmas,
    setup_logging,
)
from .data_loader import (  # noqa: F401
    count_labels,
    create_or_load_dataset,
    get_split_view,
    load_yolo_dataset,
)
from .raw_data_analysis import (  # noqa: F401
    compute_class_distribution,
    compute_embeddings,
    compute_visualization,
    run_mistakenness,
    run_raw_analysis,
)
from .model_inference_eval import (  # noqa: F401
    evaluate_predictions,
    evaluate_semantic_segmentation,
    load_predictions_from_coco,
    run_model_eval,
    run_ultralytics_inference,
)
from .error_analysis import (  # noqa: F401
    compute_error_distribution,
    launch_app,
    run_error_analysis,
    save_error_views,
)

__all__ = [
    "__version__",
    "COCO_KEYPOINT_SIGMAS",
    "DEFAULT_DATASET_YAML",
    "DEFAULT_OUTPUT_ROOT",
    "TASK_CHOICES",
    "TaskConfig",
    "default_config",
    "load_dataset_yaml",
    "parse_keypoint_sigmas",
    "setup_logging",
    "count_labels",
    "create_or_load_dataset",
    "get_split_view",
    "load_yolo_dataset",
    "compute_class_distribution",
    "compute_embeddings",
    "compute_visualization",
    "run_mistakenness",
    "run_raw_analysis",
    "evaluate_predictions",
    "evaluate_semantic_segmentation",
    "load_predictions_from_coco",
    "run_model_eval",
    "run_ultralytics_inference",
    "compute_error_distribution",
    "launch_app",
    "run_error_analysis",
    "save_error_views",
]
