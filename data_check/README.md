# data_check：YOLOv8 数据集质量与误检漏检分析

> **第一次使用请先看：[使用说明/操作手册.md](使用说明/操作手册.md)**
> 手册逐项说明了所有参数、输出文件、字段含义和常见问题。
>
> **分析结果不会看？** 见 [使用说明/输出文件阅读指南.md](使用说明/输出文件阅读指南.md)：
> 逐图逐字段解释 `outputs/`，并附一键汇总脚本
> [使用说明/summarize_outputs.py](使用说明/summarize_outputs.py)。

本目录是对原项目 `fiftyone_file` 的**增量扩展**，不修改
`check_dataset.py`、`coco_adapter.py` 等原脚本。

支持三类任务：

| 任务 | YOLO 标签格式 | FiftyOne 标签类型 | 评估 API |
|---|---|---|---|
| `detect` | `cls cx cy w h` | `fo.Detections` | `evaluate_detections`（bbox IoU） |
| `segment` | `cls x1 y1 x2 y2 ...` | `fo.Polylines(filled=True)` | `evaluate_detections`（多边形/mask IoU） |
| `pose` | `cls cx cy w h x1 y1 v1 ...` | `fo.Keypoints` | `evaluate_detections`（COCO OKS） |

> **重要版本说明（FiftyOne 1.22.x）**
>
> - 没有 `evaluate_keypoints` 这个 API。姿态估计也用
>   `evaluate_detections`，当字段是 `fo.Keypoints` 时自动使用 COCO OKS。
> - 实例分割用 `fo.Polylines(closed=True, filled=True)` 存多边形，
>   `evaluate_detections` 会用**多边形几何 IoU**（等价二值 mask IoU），
>   需要安装 `shapely`。
> - `evaluate_segmentations` 只用于**语义分割**（`fo.Segmentation`，
>   每像素一个类别 id），不是 YOLO 的实例多边形。`segment` 任务可加
>   `--semantic-eval` 把实例多边形栅格化后做像素级评估。

---

## 1. 文件结构

```text
fiftyone_file/
├── check_dataset.py              # 原脚本，未修改
├── coco_adapter.py               # 原脚本，未修改
├── onnx_fp_fn/                   # 之前新增的 ONNX FP/FN 流程
└── data_check/                   # 本扩展
    ├── __init__.py
    ├── config.py                 # 路径、任务配置、日志
    ├── data_loader.py            # YOLO -> FiftyOne
    ├── coco_loader.py            # COCO JSON -> FiftyOne（三种任务）
    ├── dataset_audit.py          # 静态审计、重复/泄漏、COCO 对账、报告
    ├── export_utils.py           # 导出 YOLO / COCO
    ├── raw_data_analysis.py      # 类别分布、嵌入、UMAP/PCA、聚类、mistakenness
    ├── model_inference_eval.py   # Ultralytics 推理 / COCO 预测加载 / 评估
    ├── error_analysis.py         # FP/FN 统计、保存视图、启动 App
    ├── main.py                   # 统一命令行入口
    ├── requirements.txt
    ├── README.md
    └── 使用说明/
        ├── 操作手册.md          # 初学者完整操作手册
        └── 代码分析说明.md
```

---

## 2. 安装

建议在现有 `fiftyone_env` 中安装缺失依赖：

```bash
pip install -r data_check/requirements.txt
```

可选：

```bash
# UMAP（没有会自动回退 PCA）
pip install umap-learn

# 只有用 --model 跑 YOLO 推理时才需要
pip install ultralytics
```

检查版本：

```bash
python -c "import fiftyone as fo; print(fo.__version__)"
# 1.22.1
```

---

## 3. 快速开始

以下命令假设当前目录是 `CV_yolov8`（即 `fiftyone_file` 的父目录）。
如果你已经在 `fiftyone_file` 目录内，把命令里的 `fiftyone_file/` 前缀去掉即可。
`--dataset-yaml`、`--model` 等路径请按实际位置调整。

> **Windows 环境注意**
>
> 直接输入 `python` 很可能指向 base 环境 `D:\anaconda_1\python.exe`，
> 它没有安装 FiftyOne，运行时会报 `No module named 'fiftyone'`。
> 请先激活环境：
>
> ```powershell
> conda activate fiftyone_env
> ```
>
> 或者显式使用该环境的解释器：
>
> ```powershell
> D:\anaconda_1\envs\fiftyone_env\python.exe D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\main.py --task detect --split val --no-launch
> ```
>
> 另外，`--no-launch` 会跑完就退出；不加它会启动 FiftyOne App 并
> **阻塞等待**，看起来像“终端没反应”，这是正常的。

### 3.1 只做原始数据质量分析（不需要模型）

单行命令（PowerShell / cmd / bash 都适用，避免续行符差异）：

```powershell
python D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\main.py --task detect --split val --no-launch
```

如果已经 `conda activate fiftyone_env`，也可以写短一点：

```powershell
python fiftyone_file\data_check\main.py --task detect --split val --no-launch
```

默认读取：

```text
D:\CV_FILE\my_FILE\CV_yolov8\datasets\Data_DeepPCB_YOLO\dataset.yaml
```

输出到：

```text
fiftyone_file/data_check/outputs/deeppcb_detect_datacheck_val/
```

### 3.2 用 YOLO 模型推理 + 评估 + FP/FN

```powershell
python fiftyone_file\data_check\main.py --task detect --split val --model D:\path\to\best.pt --conf-threshold 0.25 --iou-threshold 0.5
```

> `.pt` 和 `.onnx` 都交给 Ultralytics 加载。需要 `torch` + `ultralytics`。

### 3.3 用已有 COCO 预测 JSON（不跑模型）

适合现有的 ONNX 流程，例如 `onnx_fp_fn/detections.json`：

```powershell
python D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\main.py --task detect --split val --predictions-json D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\onnx_fp_fn\detections.json
```

要求 JSON 是**完整 COCO 字典**，包含 `images`、`categories`、`annotations`。
如果只有裸 annotation 列表，先用 `onnx_fp_fn/wrap_pred_coco.py` 包装。

### 3.4 实例分割

```powershell
python fiftyone_file\data_check\main.py --task segment --dataset-yaml D:\path\to\seg_dataset.yaml --split val --model D:\path\to\seg_best.pt
```

可选像素级语义评估，追加 `--semantic-eval`：

```powershell
python fiftyone_file\data_check\main.py --task segment --dataset-yaml D:\path\to\seg_dataset.yaml --split val --model D:\path\to\seg_best.pt --semantic-eval
```

### 3.5 姿态估计

```powershell
python fiftyone_file\data_check\main.py --task pose --dataset-yaml D:\path\to\pose_dataset.yaml --split val --model D:\path\to\pose_best.pt --keypoint-sigmas coco17
```

`--keypoint-sigmas` 支持：

- `coco17`：COCO 17 点官方 sigma
- `0.026,0.025,...`：逗号分隔
- 不传：FiftyOne 默认 `sigma=1.0`

### 3.6 只评估已有预测字段

如果数据集里已经有 `predictions` 字段：

```powershell
python fiftyone_file\data_check\main.py --task detect --split val --eval-only
```

### 3.7 直接使用 COCO 标注（不转 YOLO）

```powershell
python fiftyone_file\data_check\main.py --task segment ^
  --coco-ann D:\CV_FILE\datasets\mini_coco\annotations_coco\instances_val2017.json ^
  --coco-images D:\CV_FILE\datasets\mini_coco\val2017 ^
  --split val --no-launch
```

COCO 模式会保留多 polygon / RLE / iscrowd / 零关键点选项；
`--coco-include-crowd`、`--coco-skip-zero-keypoints` 可调整语义。

### 3.8 静态审计 + 导出

每次运行默认会做静态审计（可用 `--no-audit` 关闭）：

```powershell
# 审计所有 split，并导出当前 val 的 GT
python fiftyone_file\data_check\main.py --task detect --split val ^
  --audit-all-splits --export yolo --export-dir D:\out\yolo_export --no-launch
```

审计输出包括格式问题、MD5 精确重复、dHash 近重复、跨 split 泄漏、
COCO ↔ YOLO 对账、统计图和 Markdown 报告。

---

## 4. 常用参数

| 参数 | 说明 |
|---|---|
| `--task` | `detect` / `segment` / `pose` |
| `--dataset-yaml` | Ultralytics 数据集 YAML |
| `--dataset-name` | 默认 `deeppcb_<task>_datacheck`，与原 `deeppcb_yolo` 隔离 |
| `--split` | `train` / `val` / `test` |
| `--model` | YOLO `.pt` / `.onnx` |
| `--predictions-json` | 完整 COCO 预测 JSON |
| `--eval-only` | 不推理，直接评估已有预测字段 |
| `--conf-threshold` | 推理置信度阈值，默认 0.25 |
| `--iou-threshold` | 评估匹配阈值，默认 0.5（姿态为 OKS 阈值） |
| `--eval-key` | 评估字段前缀，默认 `eval` |
| `--no-embeddings` | 跳过嵌入 / 降维 / 聚类 |
| `--viz-method` | `umap` / `pca` / `tsne`，没有 umap 自动回退 |
| `--no-mistakenness` | 跳过疑似标注错误计算 |
| `--skip-raw` / `--skip-eval` / `--skip-errors` | 跳过对应流程 |
| `--no-launch` | 不启动 App（适合服务器/批处理） |
| `--overwrite` | 删除并重建**由 data_check 创建**的数据集 |
| `--reload` | 重新解析并替换当前 split（默认复用已有样本，保留 predictions/eval/embeddings） |
| `--allow-existing-dataset` | 允许复用没有 `created_by=data_check` 标记的数据集（谨慎） |
| `--strict-missing-labels` | 标签文件缺失直接报错（默认记录并继续） |
| `--keep-corrupt` | 保留无法读取的图片（默认跳过） |
| `--coco-ann` / `--coco-images` | 直接读取 COCO 标注作为 GT |
| `--coco-include-crowd` | 把 `iscrowd=1` 纳入 GT |
| `--coco-skip-zero-keypoints` | pose 跳过零关键点 GT |
| `--coco-crosscheck` | COCO 与 YOLO 逐图数量对账 |
| `--limit` | 每个 split 最多处理 N 张 |
| `--no-audit` | 关闭静态审计 |
| `--audit-all-splits` | 审计 train/val/test 全部 split |
| `--no-near-dup` | 关闭近重复检测 |
| `--near-dup-hamming` / `--near-dup-mad` / `--near-dup-diff-ratio` | 近重复判定阈值 |
| `--export {yolo,coco}` / `--export-dir` | 导出 GT |
| `--export-split` | 指定导出 split |

---

## 5. 输出文件

输出目录：`data_check/outputs/<dataset_name>_<split>/`

### 原始数据质量分析

| 文件 | 内容 |
|---|---|
| `class_distribution_<task>_<split>.csv` | 逐类实例数、图片数、面积统计 |
| `image_stats_<task>_<split>.csv` | 逐图 GT 数、尺寸、面积、aspect（JSON 内含 count/min/max/mean/median） |
| `image_class_stats_<task>_<split>.csv` | 逐图逐类长表，可直接筛选每类面积/aspect 的最小、最大、均值、中位数 |
| `dataset_summary_<task>_<split>.json` | 汇总：类别不平衡、负样本、每图实例数等 |
| `label_issues_<task>_<split>.csv` | 标签缺失/格式错误/坏图 |
| `embedding_points_<task>_<split>_<method>.csv` | 2D 可视化坐标 |
| `embedding_classes_*.png` | 按主类别着色的散点图 |
| `clusters_<task>_<split>.csv` | 聚类结果 |
| `cluster_scatter_*.png` | 按 cluster 着色 |
| `mistakenness_<task>_<split>.csv` | `mistakenness` / `possible_missing` / `possible_spurious` |
| `run_<task>_<split>.log` | 完整运行日志 |

### 模型评估 / FP-FN

| 文件 | 内容 |
|---|---|
| `eval_results_<task>_<split>.json` | FiftyOne 官方评估结果（报告、mAP 等） |
| `per_detection_<task>_<split>.csv` | 逐预测/逐 GT：状态、类别、置信度、bbox、IoU、错误类型 |
| `per_image_<task>_<split>.csv` | 逐图 TP/FP/FN、P/R、各错误类型数量 |
| `per_class_<task>_<split>.csv` | 逐类 P/R/F1、FP/FN 类型 |
| `error_summary_<task>_<split>.json` | 总数、逐类、错误类型汇总 |
| `semantic_eval_<task>_<split>.json` | 可选：语义分割像素级指标 |

### 静态审计 / 导出

| 文件 | 内容 |
|---|---|
| `audit_issues_<task>_<split>.csv` | 格式、越界、坏图、重复、泄漏等问题 |
| `audit_images_<task>_<split>.csv` | 逐图尺寸、MD5、dHash、实例数 |
| `audit_summary_<task>_<split>.json` | 审计汇总 |
| `duplicates_exact_*.csv` | MD5 精确重复 |
| `duplicates_near_*.csv` | dHash 近重复 + 标注冲突 |
| `cross_split_leakage_*.csv` | 跨 split 泄漏 |
| `coco_yolo_crosscheck_*.csv` | COCO 与 YOLO 数量对账 |
| `coco_audit_*.json` | COCO 标注自身审计 |
| `audit_plot_*.png` | 类别、面积、宽高比、尺寸、中心热力图 |
| `audit_report_<task>_<split>.md` | Markdown 总结报告 |
| `<export_dir>/` | `--export` 生成的 YOLO 或 COCO 数据 |

---

## 6. FiftyOne 字段说明

`evaluate_detections` 会写：

### 样本级

- `<eval_key>_tp`：该图 TP 数
- `<eval_key>_fp`：该图 FP 数
- `<eval_key>_fn`：该图 FN 数

### 对象级（每个预测/GT 标签上）

- `<eval_key>`：`"tp"` / `"fp"` / `"fn"`
- `<eval_key>_id`：匹配到的对象 id
- `<eval_key>_iou`：匹配 IoU；姿态任务是 **OKS**

### 自建字段

- `split`：`train` / `val` / `test`
- `image_width` / `image_height`
- `label_file_exists`
- `num_objects` / `is_negative`
- `label_error`
- `ground_truth`：GT 主字段
- `predictions`：预测主字段
- `ground_truth_boxes` / `predictions_boxes`：segment/pose 的框（用于
  App 可视化、mistakenness、定位误差分析）
- `viz_points`：2D 嵌入坐标
- `cluster_id`：KMeans 聚类 id
- `mistakenness` / `possible_missing` / `possible_spurious`：Brain 结果

---

## 7. App 里怎么看 FP/FN

运行结束后会自动保存这些视图：

| 视图 | 作用 |
|---|---|
| `<task>_fp_<split>` | 有 FP 的图片 |
| `<task>_fn_<split>` | 有 FN 的图片 |
| `<task>_errors_<split>` | 有 FP 或 FN 的图片 |
| `<task>_fp_only_<split>` | **只显示 FP 预测** |
| `<task>_fn_only_<split>` | **只显示 FN 的 GT** |
| `<task>_errors_only_<split>` | FP 预测 + FN GT 同时显示 |

底层筛选逻辑：

```python
from fiftyone import ViewField as F

fp_view = view.match(F("eval_fp") > 0)

# 标签级：只保留 eval=="fp" 的预测
# only_matches=False 保证没有匹配标签的样本不被丢掉
fp_only = fp_view.filter_labels(
    "predictions",
    F("eval") == "fp",
    only_matches=False,
)
```

在 App 左侧字段面板还可以对以下字段做任意阈值筛选：

- `predictions.detections.confidence`
- `predictions.detections.eval_iou`
- `predictions.detections.area_px`（如果自行加了字段）
- `image_width` / `image_height` / `num_objects`

---

## 8. FP / FN 错误类型

### FP（误检）

| 类型 | 判定 |
|---|---|
| `duplicate` | 与同类 GT 的 IoU >= `iou_threshold`，但该 GT 已被更高分预测匹配 |
| `localization` | 与同类 GT 的 IoU 在 `loc_iou_threshold` ~ `iou_threshold` 之间 |
| `class_confusion` | 与不同类别 GT 的 IoU >= `iou_threshold` |
| `background` | 与任何 GT 都没有足够重叠 |

### FN（漏检）

| 类型 | 判定 |
|---|---|
| `small_object` | GT 像素面积 < `--small-area-px` |
| `missed` | 其它漏检 |

> 姿态任务的 FP/FN 状态来自关键点字段（OKS 匹配）；上面的
> “定位”细分用关键点 bbox IoU 作为近似，仅用于归类，不改变官方评估结果。

---

## 9. 代码调用示例

### 9.1 加载数据集

```python
from data_check.config import TaskConfig
from data_check.data_loader import load_yolo_dataset, get_split_view

cfg = TaskConfig(task="detect", split="val")
cfg.validate()

ds = load_yolo_dataset(cfg)
view = get_split_view(ds, cfg.split)
print(len(view))
```

### 9.2 推理 + 评估

```python
from data_check.model_inference_eval import run_model_eval

cfg.model_path = "runs/detect/train/weights/best.pt"
run_model_eval(ds, view, cfg)
```

### 9.3 FP/FN 分析

```python
from data_check.error_analysis import (
    compute_error_distribution,
    save_error_views,
)

summary = compute_error_distribution(view, ds, cfg)
views = save_error_views(ds, view, cfg)
print(summary["fp_types"])
```

### 9.4 原始数据质量

```python
from data_check.raw_data_analysis import run_raw_analysis

summary = run_raw_analysis(view, ds, cfg)
print(summary["class_counts"])
```

---

## 10. 常见问题

### Q1：`RuntimeError: 模型推理需要 ultralytics（以及 torch）`

当前环境没装 Ultralytics。二选一：

```bash
pip install ultralytics
```

或改用已有 COCO 预测：

```bash
--predictions-json path/to/predictions.json
```

### Q2：`PackageError: ... requires shapely`

实例分割多边形 IoU 需要 shapely：

```bash
pip install shapely
```

### Q3：UMAP 报错 / 很慢

没有 `umap-learn` 时会自动回退 PCA。也可以显式：

```bash
--viz-method pca
```

### Q4：端口 5151 被占用

程序会自动尝试随机端口。也可以：

```bash
--app-port 5152
```

### Q5：数据集已存在 / 想重建

默认会**复用**同 split 的已有样本，因此 `--eval-only`、重跑原始分析不会
丢掉之前的 `predictions`、`eval_*`、`viz_points` 等字段。

- 只重新读取 YOLO 标签（保留其它 split）：

  ```bash
  --reload
  ```

- 彻底删除并重建整个数据集：

  ```bash
  --overwrite
  ```

如果同名数据集不是本工具创建的，程序会拒绝删除，避免误删
`deeppcb_yolo`。确实要复用请加：

```bash
--allow-existing-dataset
```

### Q6：姿态数据集没有 `kpt_shape`

`data_loader` 会按每行 `5 + 3*K` 推断 K，并给出 warning。最好在 YAML 写：

```yaml
kpt_shape: [17, 3]
```

### Q7：分割数据集标签是 RLE / mask 图片

本工具当前读取的是 YOLO 多边形格式（`cls x1 y1 ...`）。如果是
COCO RLE 或 PNG mask：

- 预测侧：`--predictions-json` 支持 COCO RLE（会自动解成最大外轮廓）。
- GT 侧：需要先把 mask 转成 YOLO 多边形，或扩展
  `data_loader.parse_label_file`。

### Q8：`view.dataset` 不存在

FiftyOne 1.22.x 的 `DatasetView` 没有 `view.dataset` 属性；本代码所有
函数都显式传 `dataset`，不要照搬旧示例。

---

## 11. 设计约束

1. **不改原脚本**：所有新增逻辑都在 `data_check/`。
2. **数据集隔离**：默认 `deeppcb_<task>_datacheck`；`create_or_load_dataset`
   会检查 `info["created_by"] == "data_check"`，拒绝误删原数据集。
3. **持久化**：`fo.Dataset(name)` 默认 `persistent=False`；本工具显式设置
   `ds.persistent = True`，否则 Python 退出后数据集会消失。
4. **鲁棒性**：坏图、缺标签、坏类别、坏行只记录 `LabelIssue`，不中断
   全量加载（除非 `--strict-missing-labels`）。
5. **无 GPU 也能跑**：原始数据分析和 COCO 预测评估不依赖 torch；
   Ultralytics 推理才需要 GPU/CPU torch。
