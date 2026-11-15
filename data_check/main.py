#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_check/main.py
==================

``data_check`` 的统一命令行入口。它把四个模块串起来：

::

    加载 YOLO 数据  ->  模型推理/评估  ->  原始数据质量分析  ->  FP/FN 分析  ->  App

支持三种任务
------------
- ``detect``  : 目标检测
- ``segment`` : 实例分割（可选语义分割像素级评估）
- ``pose``    : 姿态估计（COCO OKS）

两种运行方式
------------
.. code-block:: bash

    # 方式 1：直接跑文件（推荐）
    python data_check/main.py --task detect --split val --no-launch

    # 方式 2：作为模块跑（需要父目录在 PYTHONPATH）
    python -m data_check.main --task detect --split val --no-launch

典型命令
--------
1. 只做原始数据质量分析（不需要模型）：

   .. code-block:: bash

       python data_check/main.py --task detect --split val

2. 用训练好的 YOLO 模型（.pt/.onnx）推理 + 评估 + 误检漏检：

   .. code-block:: bash

       python data_check/main.py --task detect --split val \\
           --model runs/detect/train/weights/best.pt

3. 用已有 COCO 预测 JSON（例如 ONNX 流程产出的 detections.json）：

   .. code-block:: bash

       python data_check/main.py --task detect --split val \\
           --predictions-json onnx_fp_fn/detections.json

4. 实例分割：

   .. code-block:: bash

       python data_check/main.py --task segment --split val \\
           --dataset-yaml /path/to/seg_dataset.yaml \\
           --model runs/segment/train/weights/best.pt

5. 姿态估计：

   .. code-block:: bash

       python data_check/main.py --task pose --split val \\
           --dataset-yaml /path/to/pose_dataset.yaml \\
           --model runs/pose/train/weights/best.pt \\
           --keypoint-sigmas coco17

安全说明
--------
- 默认写入全新的 FiftyOne 数据集 ``deeppcb_<task>_datacheck``，不会修改
  原有 ``deeppcb_yolo`` 或原项目脚本。
- ``--overwrite`` 会删除同名 **由 data_check 创建** 的数据集；如果数据集
  没有 ``created_by=data_check`` 标记，会拒绝删除。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import fiftyone as fo
    from fiftyone import ViewField as F
except ModuleNotFoundError as exc:
    # 最常见的“运行没反应/直接退出”：用了 base 环境，而不是 fiftyone_env。
    if getattr(exc, "name", "") == "fiftyone":
        sys.stderr.write(
            "\n[环境错误] 当前 Python 没有安装 fiftyone。\n"
            f"  当前解释器: {sys.executable}\n"
            "请使用 FiftyOne 环境运行，例如：\n"
            "  conda activate fiftyone_env\n"
            f"  python \"{Path(__file__).resolve()}\" --task detect --split val --no-launch\n"
            "或者直接指定环境解释器（本机路径示例）：\n"
            "  D:\\anaconda_1\\envs\\fiftyone_env\\python.exe "
            f"\"{Path(__file__).resolve()}\" --task detect --split val --no-launch\n"
        )
        raise SystemExit(2) from exc
    raise

# 同时兼容 `python data_check/main.py` 和 `python -m data_check.main`
try:
    from .config import (
        DEFAULT_DATASET_YAML,
        DEFAULT_OUTPUT_ROOT,
        TASK_CHOICES,
        TaskConfig,
        describe_device,
        parse_keypoint_sigmas,
        setup_logging,
    )
    from .coco_loader import load_coco_dataset
    from .data_loader import get_split_view, load_yolo_dataset
    from .dataset_audit import run_dataset_audit
    from .error_analysis import (
        compute_error_distribution,
        launch_app,
        save_error_views,
    )
    from .export_utils import export_dataset
    from .model_inference_eval import run_model_eval
    from .raw_data_analysis import run_raw_analysis
except ImportError:  # pragma: no cover
    from config import (  # type: ignore
        DEFAULT_DATASET_YAML,
        DEFAULT_OUTPUT_ROOT,
        TASK_CHOICES,
        TaskConfig,
        describe_device,
        parse_keypoint_sigmas,
        setup_logging,
    )
    from coco_loader import load_coco_dataset  # type: ignore
    from data_loader import get_split_view, load_yolo_dataset  # type: ignore
    from dataset_audit import run_dataset_audit  # type: ignore
    from error_analysis import (  # type: ignore
        compute_error_distribution,
        launch_app,
        save_error_views,
    )
    from export_utils import export_dataset  # type: ignore
    from model_inference_eval import run_model_eval  # type: ignore
    from raw_data_analysis import run_raw_analysis  # type: ignore


logger = logging.getLogger("data_check.main")


# ---------------------------------------------------------------------------
# 1. 命令行参数
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data_check",
        description=(
            "YOLOv8 数据集质量分析 + 模型误检/漏检分析（FiftyOne）。"
            "支持 detect / segment / pose。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 只分析原始数据
  python data_check/main.py --task detect --split val --no-launch

  # 模型推理 + 评估 + FP/FN
  python data_check/main.py --task detect --split val --model best.pt

  # 使用已有 COCO 预测
  python data_check/main.py --task detect --split val \\
      --predictions-json onnx_fp_fn/detections.json

  # 实例分割
  python data_check/main.py --task segment --split val \\
      --dataset-yaml datasets/seg/dataset.yaml --model best.pt

  # 姿态估计
  python data_check/main.py --task pose --split val \\
      --dataset-yaml datasets/pose/dataset.yaml --model best.pt \\
      --keypoint-sigmas coco17

注意:
  --overwrite 只删除由本工具创建（created_by=data_check）的数据集。
""",
    )

    # -------------------- 任务与数据 --------------------
    g = parser.add_argument_group("任务与数据")
    g.add_argument(
        "--task", default="detect", choices=TASK_CHOICES,
        help="任务类型：detect / segment / pose（默认 detect）",
    )
    g.add_argument(
        "--dataset-yaml", default=str(DEFAULT_DATASET_YAML),
        help="Ultralytics 数据集 YAML（默认 DeepPCB 检测数据集）",
    )
    g.add_argument(
        "--dataset-name", default=None,
        help="FiftyOne 数据集名（默认 deeppcb_<task>_datacheck）",
    )
    g.add_argument(
        "--split", default="val",
        help="使用哪个 split：train / val / test（默认 val）",
    )
    g.add_argument(
        "--limit", type=int, default=0,
        help="每个 split 最多处理 N 张图；0 表示不限制（调试用）",
    )

    # -------------------- COCO 直接作为 GT --------------------
    g = parser.add_argument_group("COCO Ground Truth")
    g.add_argument(
        "--coco-ann", default=None,
        help="直接读取 COCO annotation JSON 作为 GT（不再需要 YOLO YAML）",
    )
    g.add_argument(
        "--coco-images", default=None,
        help="COCO 图片目录；不传时根据 annotation 路径和 file_name 推导",
    )
    g.add_argument(
        "--coco-include-crowd", action="store_true",
        help="把 iscrowd=1 的标注也纳入 GT（默认跳过）",
    )
    g.add_argument(
        "--coco-skip-zero-keypoints", action="store_true",
        help="pose：跳过 num_keypoints=0 的 GT（默认保留）",
    )
    g.add_argument(
        "--coco-crosscheck", default=None,
        help="用 COCO JSON 与 YOLO 标签逐图对账（只比较数量）",
    )

    # -------------------- 模型 / 预测 --------------------
    g = parser.add_argument_group("模型 / 预测")
    g.add_argument(
        "--model", default=None,
        help="YOLO 权重（.pt/.onnx）。需要 ultralytics + torch。",
    )
    g.add_argument(
        "--predictions-json", default=None,
        help="已有完整 COCO 预测 JSON；不跑模型时使用。",
    )
    g.add_argument(
        "--eval-only", action="store_true",
        help="不推理，直接评估数据集中已有的预测字段。",
    )
    g.add_argument("--conf-threshold", type=float, default=0.25,
                   help="推理置信度阈值（默认 0.25）")
    g.add_argument("--iou-threshold", type=float, default=0.5,
                   help="评估匹配 IoU / OKS 阈值（默认 0.5）")
    g.add_argument("--imgsz", type=int, default=640, help="推理尺寸（默认 640）")
    g.add_argument("--batch-size", type=int, default=16,
                   help="推理 batch（Ultralytics stream 模式下仅作记录）")
    g.add_argument("--max-det", type=int, default=300,
                   help="每图最多检测数（默认 300）")
    g.add_argument("--device", default="auto",
                   help="auto / cpu / 0 / cuda:0（默认 auto）")

    # -------------------- 字段与评估 --------------------
    g = parser.add_argument_group("字段与评估")
    g.add_argument("--label-field", default="ground_truth",
                   help="GT 字段名（默认 ground_truth）")
    g.add_argument("--pred-field", default="predictions",
                   help="预测字段名（默认 predictions）")
    g.add_argument("--gt-boxes-field", default="ground_truth_boxes",
                   help="segment/pose 的 GT 框字段名")
    g.add_argument("--pred-boxes-field", default="predictions_boxes",
                   help="segment/pose 的预测框字段名")
    g.add_argument("--semantic-gt-field", default="ground_truth_semantic",
                   help="语义分割 GT 字段名")
    g.add_argument("--semantic-pred-field", default="predictions_semantic",
                   help="语义分割预测字段名")
    g.add_argument("--semantic-eval", action="store_true",
                   help="segment 任务额外做像素级语义分割评估")
    g.add_argument("--eval-key", default="eval",
                   help="评估字段前缀（默认 eval）")
    g.add_argument(
        "--keypoint-sigmas", default=None,
        help="姿态 OKS sigma：'coco17' 或逗号分隔浮点数；默认 FiftyOne 默认值",
    )
    g.add_argument("--loc-iou-threshold", type=float, default=0.1,
                   help="FP 定位误差下限 IoU（默认 0.1）")
    g.add_argument("--small-area-px", type=float, default=1024.0,
                   help="FN 小目标面积阈值（像素，默认 1024）")

    # -------------------- Brain / 可视化 --------------------
    g = parser.add_argument_group("Brain / 可视化")
    g.add_argument("--no-embeddings", action="store_false",
                   dest="compute_embeddings",
                   help="跳过嵌入 / UMAP / 聚类")
    g.add_argument("--viz-method", default="umap",
                   choices=("umap", "pca", "tsne"),
                   help="降维方法（没有 umap 时自动回退 PCA）")
    g.add_argument("--embedding-model", default=None,
                   help="FiftyOne zoo 嵌入模型，例如 resnet18-imagenet-torch")
    g.add_argument("--embedding-device", default="auto",
                   help="嵌入模型计算设备：auto / cpu / cuda:0 / 0 / mps（默认 auto，"
                        "GPU 可用时自动用 GPU，否则回退 CPU）")
    g.add_argument("--num-clusters", type=int, default=20,
                   help="KMeans 聚类数（默认 20）")
    g.add_argument("--no-mistakenness", action="store_false",
                   dest="compute_mistakenness",
                   help="跳过 compute_mistakenness")
    g.add_argument("--no-plots", action="store_false", dest="plot_embeddings",
                   help="不保存 matplotlib 散点图")

    # -------------------- 静态审计 / 重复检测 --------------------
    g = parser.add_argument_group("静态审计 / 重复检测")
    g.add_argument("--no-audit", action="store_false", dest="audit_enabled",
                   help="跳过静态数据审计（格式、重复、泄漏、统计图、报告）")
    g.add_argument("--audit-all-splits", action="store_true",
                   help="审计 YAML 中所有存在的 split（train/val/test）")
    g.add_argument("--no-near-dup", action="store_false", dest="near_dup",
                   help="跳过 dHash 近重复检测")
    g.add_argument("--near-dup-max-pairs", type=int, default=500,
                   help="最多记录多少对近重复（默认 500）")
    g.add_argument("--near-dup-hamming", type=int, default=6,
                   help="dHash 汉明距离阈值（默认 6，越小越严格）")
    g.add_argument("--near-dup-mad", type=float, default=8.0,
                   help="像素平均绝对差阈值（默认 8.0）")
    g.add_argument("--near-dup-diff-ratio", type=float, default=0.003,
                   help="强差异像素占比上限（默认 0.003）")
    g.add_argument("--no-audit-plots", action="store_false", dest="audit_plots",
                   help="不生成审计统计图")
    g.add_argument("--no-markdown", action="store_false", dest="write_markdown",
                   help="不生成 Markdown 审计报告")

    # -------------------- 导出 --------------------
    g = parser.add_argument_group("导出")
    g.add_argument("--export", default=None, choices=("yolo", "coco"),
                   help="导出当前 split 的 GT：yolo / coco")
    g.add_argument("--export-dir", default=None,
                   help="导出目录（--export 时必填）")
    g.add_argument("--export-split", default=None,
                   help="导出哪个 split（默认与 --split 相同）")
    g.add_argument("--no-export-copy-images", action="store_false",
                   dest="export_copy_images",
                   help="导出时不复制图片，只写标签/JSON")

    # -------------------- 输出 / App --------------------
    g = parser.add_argument_group("输出 / App")
    g.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT),
                   help="输出根目录")
    g.add_argument("--run-name", default=None,
                   help="本次运行子目录名（默认 <dataset>_<split>）")
    g.add_argument("--app-port", type=int, default=5151,
                   help="FiftyOne App 端口（默认 5151）")
    g.add_argument("--no-launch", action="store_false", dest="launch_app",
                   help="不启动 FiftyOne App")

    # -------------------- 数据集加载 --------------------
    g = parser.add_argument_group("数据集加载")
    g.add_argument("--overwrite", action="store_true",
                   help="删除并重建由 data_check 创建的 FiftyOne 数据集")
    g.add_argument("--reload", action="store_true",
                   help="重新解析并替换当前 split（默认复用已有样本，"
                        "保留 predictions/eval/embeddings）")
    g.add_argument("--allow-existing-dataset", action="store_true",
                   help="允许复用没有 data_check 标记的已有数据集（谨慎）")
    g.add_argument("--keep-corrupt", action="store_true",
                   help="保留无法读取的图片（默认跳过）")
    g.add_argument("--strict-missing-labels", action="store_true",
                   help="标签文件缺失时直接报错（默认记录 issue 并继续）")

    # -------------------- 流程开关 --------------------
    g = parser.add_argument_group("流程开关")
    g.add_argument("--skip-raw", action="store_true",
                   help="跳过原始数据质量分析")
    g.add_argument("--skip-eval", action="store_true",
                   help="跳过模型推理 / 评估")
    g.add_argument("--skip-errors", action="store_true",
                   help="跳过 FP/FN 分析")
    g.add_argument("--log-level", default="INFO",
                   choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                   help="日志级别（默认 INFO）")

    return parser


# ---------------------------------------------------------------------------
# 2. 参数 -> TaskConfig
# ---------------------------------------------------------------------------

def config_from_args(args: argparse.Namespace) -> TaskConfig:
    cfg = TaskConfig(
        task=args.task,
        dataset_yaml=Path(args.dataset_yaml),
        dataset_name=args.dataset_name,
        split=str(args.split).lower().strip(),
        limit=int(args.limit),
        coco_ann=Path(args.coco_ann) if args.coco_ann else None,
        coco_images=Path(args.coco_images) if args.coco_images else None,
        coco_include_crowd=bool(args.coco_include_crowd),
        coco_skip_zero_keypoints=bool(args.coco_skip_zero_keypoints),
        coco_crosscheck=Path(args.coco_crosscheck) if args.coco_crosscheck else None,
        audit_enabled=bool(args.audit_enabled),
        audit_all_splits=bool(args.audit_all_splits),
        near_dup=bool(args.near_dup),
        near_dup_max_pairs=int(args.near_dup_max_pairs),
        near_dup_hamming=int(args.near_dup_hamming),
        near_dup_mad=float(args.near_dup_mad),
        near_dup_diff_ratio=float(args.near_dup_diff_ratio),
        audit_plots=bool(args.audit_plots),
        write_markdown=bool(args.write_markdown),
        export_format=args.export,
        export_dir=Path(args.export_dir) if args.export_dir else None,
        export_split=args.export_split,
        export_copy_images=bool(args.export_copy_images),
        model_path=Path(args.model) if args.model else None,
        predictions_json=Path(args.predictions_json) if args.predictions_json else None,
        eval_only=bool(args.eval_only),
        imgsz=int(args.imgsz),
        batch_size=int(args.batch_size),
        device=str(args.device),
        max_det=int(args.max_det),
        conf_threshold=float(args.conf_threshold),
        iou_threshold=float(args.iou_threshold),
        label_field=args.label_field,
        pred_field=args.pred_field,
        gt_boxes_field=args.gt_boxes_field,
        pred_boxes_field=args.pred_boxes_field,
        semantic_gt_field=args.semantic_gt_field,
        semantic_pred_field=args.semantic_pred_field,
        semantic_eval=bool(args.semantic_eval),
        eval_key=args.eval_key,
        keypoint_sigmas=parse_keypoint_sigmas(args.keypoint_sigmas),
        loc_iou_threshold=float(args.loc_iou_threshold),
        small_area_px=float(args.small_area_px),
        compute_embeddings=bool(args.compute_embeddings),
        visualization_method=args.viz_method,
        embedding_model=args.embedding_model,
        embedding_device=(str(args.embedding_device).strip().lower() or "auto"),
        num_clusters=int(args.num_clusters),
        compute_mistakenness=bool(args.compute_mistakenness),
        output_dir=Path(args.output_dir),
        run_name=args.run_name,
        app_port=int(args.app_port),
        launch_app=bool(args.launch_app),
        plot_embeddings=bool(args.plot_embeddings),
        overwrite_dataset=bool(args.overwrite),
        reload_dataset=bool(args.reload),
        allow_existing_dataset=bool(args.allow_existing_dataset),
        skip_corrupt_images=not bool(args.keep_corrupt),
        allow_missing_labels=not bool(args.strict_missing_labels),
        log_level=args.log_level.upper(),
    )
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# 3. 辅助函数
# ---------------------------------------------------------------------------

def _get_view(dataset: fo.Dataset, config: TaskConfig) -> fo.DatasetView:
    """取 split 视图，并按 --limit 截断（只影响本次分析，不改数据集）。"""
    view = get_split_view(dataset, config.split)
    if config.limit and config.limit > 0:
        view = view.limit(config.limit)
    return view


def _eval_totals(
    view: fo.DatasetView,
    eval_key: str,
) -> Optional[Tuple[int, int, int]]:
    """从样本级字段读取 TP / FP / FN 总数。"""
    schema = view.get_field_schema()
    if f"{eval_key}_tp" not in schema:
        return None
    try:
        tp = int(sum(int(v or 0) for v in view.values(f"{eval_key}_tp")))
        fp = int(sum(int(v or 0) for v in view.values(f"{eval_key}_fp")))
        fn = int(sum(int(v or 0) for v in view.values(f"{eval_key}_fn")))
        return tp, fp, fn
    except Exception:
        return None


def _print_final_summary(
    dataset: fo.Dataset,
    view: fo.DatasetView,
    config: TaskConfig,
    eval_totals: Optional[Tuple[int, int, int]],
    error_summary: Optional[Dict[str, Any]],
    error_views: Dict[str, fo.DatasetView],
    app_will_launch: bool,
    audit_summary: Optional[Dict[str, Any]] = None,
    export_summary: Optional[Dict[str, Any]] = None,
) -> None:
    print("\n" + "=" * 72)
    print("data_check 运行完成")
    print("=" * 72)
    print(f"任务        : {config.task}")
    print(f"数据集      : {config.resolved_dataset_name}")
    print(f"split       : {config.split}")
    print(f"图片数      : {len(view)}")
    print(f"GT 字段     : {config.label_field}")
    print(f"预测字段    : {config.pred_field}")
    print(f"eval_key    : {config.eval_key}")
    print(f"输出目录    : {config.run_dir}")

    if eval_totals is not None:
        tp, fp, fn = eval_totals
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        print("\n评估总计:")
        print(f"  TP={tp}  FP={fp}  FN={fn}")
        print(f"  Precision={precision:.4f}  Recall={recall:.4f}")

    if error_summary:
        print("\nFP/FN 类型:")
        print(f"  FP: {error_summary.get('fp_types', {})}")
        print(f"  FN: {error_summary.get('fn_types', {})}")

    if audit_summary:
        print("\n静态审计:")
        levels = audit_summary.get("issue_counts_by_level", {})
        print(f"  问题 INFO/WARN/ERROR: "
              f"{levels.get('INFO', 0)} / {levels.get('WARN', 0)} / "
              f"{levels.get('ERROR', 0)}")
        dup = audit_summary.get("duplicates", {})
        print(f"  精确重复组={dup.get('exact_groups', 0)}  "
              f"近重复对={dup.get('near_duplicate_count', 0)}  "
              f"泄漏={len(dup.get('leakage_rows', []))}")
        if audit_summary.get("report_path"):
            print(f"  报告: {audit_summary['report_path']}")

    if export_summary:
        print("\n导出:")
        print(f"  格式={export_summary.get('format')}  "
              f"图片={export_summary.get('images')}  "
              f"对象={export_summary.get('objects')}")
        print(f"  目录={export_summary.get('dir')}")

    if error_views:
        print("\nSaved views:")
        for name, v in error_views.items():
            print(f"  {name:<32s} {len(v):>5d} samples")

    # 输出文件列表
    files = sorted(Path(config.run_dir).glob("*"))
    if files:
        print("\n输出文件:")
        for p in files:
            if p.is_file():
                try:
                    size_kb = p.stat().st_size / 1024
                    print(f"  {p.name:<52s} {size_kb:8.1f} KB")
                except OSError:
                    print(f"  {p.name}")

    print("\n提示:")
    print("  - 在 App 左侧 Saved views 里选择 *_fp_only_* / *_fn_only_* /")
    print("    *_errors_only_* 查看 FP/FN。")
    print("  - 字段面板可对 confidence、eval_iou、area_px 等做任意阈值筛选。")
    print("  - 原始脚本 check_dataset.py 等未被修改。")
    if app_will_launch:
        print("  - 正在启动 FiftyOne App；关闭标签页或 Ctrl+C 结束。")
    else:
        print("  - 已指定 --no-launch，未启动 App。")
    print("=" * 72)


# ---------------------------------------------------------------------------
# 4. 主流程
# ---------------------------------------------------------------------------

def run(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # 先构造配置（会创建输出目录），再配置日志
    try:
        config = config_from_args(args)
    except Exception as exc:
        print(f"[参数/配置错误] {exc}", file=sys.stderr)
        return 2

    log_file = config.run_dir / f"run_{config.task}_{config.split}.log"
    setup_logging(config.log_level, log_file=log_file)
    logger.info("FiftyOne version: %s", fo.__version__)
    logger.info("任务=%s, split=%s, 数据集=%s",
                config.task, config.split, config.resolved_dataset_name)
    logger.info("输出目录: %s", config.run_dir)
    logger.info("推理设备: %s", describe_device(config.device))
    logger.info("嵌入设备: %s", describe_device(config.embedding_device))

    # -------------------- 1. 加载数据 --------------------
    print("\n" + "=" * 72)
    print("data_check: YOLOv8 数据集质量 & 误检漏检分析")
    print("=" * 72)
    print(f"任务={config.task}  split={config.split}  "
          f"数据集={config.resolved_dataset_name}")

    try:
        if config.coco_ann is not None:
            dataset = load_coco_dataset(config)
        else:
            dataset = load_yolo_dataset(config)
    except Exception as exc:
        logger.exception("加载数据集失败")
        print(f"\n[数据集加载失败] {exc}", file=sys.stderr)
        return 1

    view = _get_view(dataset, config)
    if len(view) == 0:
        logger.error("split=%s 没有样本，可用字段值: %s",
                     config.split, dataset.distinct("split"))
        print(f"[错误] split={config.split!r} 没有样本", file=sys.stderr)
        return 1

    print(f"已加载 {len(view)} 张图片（dataset={dataset.name}）")

    # -------------------- 2. 模型推理 / 评估 --------------------
    eval_done = False
    should_eval = (
        not args.skip_eval
        and (config.model_path is not None
             or config.predictions_json is not None
             or config.eval_only)
    )
    if should_eval:
        try:
            results = run_model_eval(dataset, view, config)
            eval_done = results is not None
        except Exception as exc:
            logger.error("模型推理 / 评估失败: %s", exc)
            logger.debug("模型推理 / 评估异常详情", exc_info=True)
            print(f"\n[模型评估失败] {exc}", file=sys.stderr)
            print("将跳过 FP/FN 分析，但仍会做原始数据质量分析。")
        # 评估会新增字段，重新取一次 view，确保后续步骤可见
        view = _get_view(dataset, config)
    else:
        logger.info("未提供 --model / --predictions-json / --eval-only，"
                    "跳过模型评估")

    # -------------------- 3. 原始数据质量分析 --------------------
    if not args.skip_raw:
        try:
            run_raw_analysis(view, dataset, config)
        except Exception as exc:
            logger.error("原始数据质量分析失败: %s", exc)
            logger.debug("原始数据质量分析异常详情", exc_info=True)
            print(f"\n[原始数据分析失败] {exc}", file=sys.stderr)

    # -------------------- 3.5 静态数据审计 --------------------
    audit_summary: Optional[Dict[str, Any]] = None
    if config.audit_enabled:
        try:
            audit_summary = run_dataset_audit(
                config,
                audit_yolo=(config.coco_ann is None),
            )
        except Exception as exc:
            logger.error("静态数据审计失败: %s", exc)
            logger.debug("静态数据审计异常详情", exc_info=True)
            print(f"\n[静态审计失败] {exc}", file=sys.stderr)
    else:
        logger.info("--no-audit：跳过静态数据审计")

    # -------------------- 4. FP/FN 分析 --------------------
    error_summary: Optional[Dict[str, Any]] = None
    error_views: Dict[str, fo.DatasetView] = {}
    if not args.skip_errors:
        schema = view.get_field_schema()
        if f"{config.eval_key}_tp" not in schema:
            logger.warning(
                "缺少评估字段 %s_tp，跳过 FP/FN 分析。"
                "请提供 --model / --predictions-json / --eval-only，"
                "或先运行评估。",
                config.eval_key,
            )
        else:
            try:
                error_summary = compute_error_distribution(
                    view, dataset, config
                )
                error_views = save_error_views(dataset, view, config)
            except Exception as exc:
                logger.error("FP/FN 分析失败: %s", exc)
                logger.debug("FP/FN 分析异常详情", exc_info=True)
                print(f"\n[FP/FN 分析失败] {exc}", file=sys.stderr)
    else:
        logger.info("--skip-errors：跳过 FP/FN 分析")

    # -------------------- 4.5 导出 --------------------
    export_summary: Optional[Dict[str, Any]] = None
    if config.export_format:
        try:
            export_summary = export_dataset(dataset, view, config)
            logger.info("导出完成: %s", export_summary)
        except Exception as exc:
            logger.error("导出失败: %s", exc)
            logger.debug("导出异常详情", exc_info=True)
            print(f"\n[导出失败] {exc}", file=sys.stderr)

    # -------------------- 5. 汇总 --------------------
    eval_totals = _eval_totals(view, config.eval_key)
    app_view = view
    error_view_name = f"{config.task}_errors_{config.split}"
    if error_view_name in error_views and len(error_views[error_view_name]) > 0:
        app_view = error_views[error_view_name]

    _print_final_summary(
        dataset=dataset,
        view=view,
        config=config,
        eval_totals=eval_totals,
        error_summary=error_summary,
        error_views=error_views,
        app_will_launch=config.launch_app,
        audit_summary=audit_summary,
        export_summary=export_summary,
    )

    # -------------------- 6. App --------------------
    if config.launch_app:
        launch_app(dataset, app_view, config)
    else:
        logger.info("--no-launch：流程结束")

    return 0


def _configure_stdio() -> None:
    """尽量让 Windows 终端正确显示中文日志。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main() -> None:
    _configure_stdio()
    try:
        code = run()
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，退出。")
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
