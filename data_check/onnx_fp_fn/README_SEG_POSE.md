# 分割 / 姿态 ONNX 精度验证与 COCO JSON 分析

本目录新增了三个文件，**不修改**原来的 `pycocotools_test.py`：

| 文件 | 作用 |
|---|---|
| `coco_task_common.py` | 公共工具：letterbox、NMS、类别映射、mask/RLE、OKS、匹配、CSV、COCO JSON |
| `pycocotools_test_seg.py` | YOLOv8-seg ONNX → COCO JSON → `COCOeval(segm)` + FP/FN |
| `pycocotools_test_pose.py` | YOLOv8-pose ONNX → COCO JSON → `COCOeval(keypoints)` + FP/FN |
| `test_seg_pose_postprocess.py` | 合成数据自测（不需要真实 ONNX 模型） |

---

## 1. 与目标检测脚本的对应关系

原 `pycocotools_test.py` 的流程是：

```text
图片 -> letterbox -> YOLOv8 detect ONNX -> NMS
     -> 完整 COCO JSON -> COCOeval(bbox)
     -> 固定 conf/IoU 的 TP/FP/FN
```

分割脚本沿用同一流程，只把后处理换成：

```text
output0: [1, 4+nc+32, 8400]
output1: [1, 32, 160, 160]

mask_coeff = output0[4+nc : 4+nc+32]
mask_logit = mask_coeff @ proto.reshape(32, -1)
mask_prob  = sigmoid(mask_logit)
```

然后：

1. 按 letterbox 的 `left/top/new_w/new_h` 裁掉灰边；
2. resize 回原图；
3. `> mask_thres` 二值化；
4. 用检测框裁剪 mask（默认开启）；
5. `cv2.findContours` → COCO polygon。

姿态脚本：

```text
output: [1, 4+nc+3K, 8400]
```

每个检测的关键点是 `(x, y, conf)`。脚本会：

1. 去掉 `left/top` 并除以 letterbox 比例 `r`；
2. 裁剪到原图范围；
3. `conf >= --kpt-conf` 记为 `v=2`，否则 `v=0`；
4. 输出 COCO `keypoints` / `num_keypoints` / `bbox`。

---

## 2. 类别映射（重要）

原 `pycocotools_test.py` 使用 `category_id = class_id`。这对 DeepPCB（类别 0..5）
成立，但对 COCO 不成立：COCO 的 `category_id` 是 1..90，中间有空洞。

新脚本默认按 GT `categories` 的 id 升序建立：

```text
模型 class_index 0 -> 最小 category_id
模型 class_index 1 -> 第二个 category_id
...
```

如果模型输出顺序与 GT 不一致，必须显式传：

```powershell
--category-ids 1,2,3,4,5,...
```

脚本启动时会打印完整的 `class_index -> category_id -> name` 映射，先核对该表。

---

## 3. 运行命令

以下命令使用 `fiftyone_env` 解释器。路径按实际位置调整。

### 3.1 实例分割

```powershell
D:\anaconda_1\envs\fiftyone_env\python.exe D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\onnx_fp_fn\pycocotools_test_seg.py `
  --model D:\CV_FILE\models\yolov8s-seg.onnx `
  --images D:\CV_FILE\datasets\mini_coco\val2017 `
  --ann D:\CV_FILE\datasets\mini_coco\annotations_coco\instances_val2017.json `
  --category-ids 1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90 `
  --limit 20 `
  --match-conf 0.25 `
  --match-iou 0.5 `
  --output-dir D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\onnx_fp_fn\outputs\seg_mini_coco
```

> `--num-classes` 默认从 GT categories 推断；上面 80 类 COCO 会得到 80。
> 如果模型是自定义类别数，用 `--num-classes` 和 `--class-names` 一起指定。

### 3.2 姿态估计

```powershell
D:\anaconda_1\envs\fiftyone_env\python.exe D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\onnx_fp_fn\pycocotools_test_pose.py `
  --model D:\CV_FILE\models\yolov8s-pose.onnx `
  --images D:\CV_FILE\datasets\mini_coco\val2017 `
  --ann D:\CV_FILE\datasets\mini_coco\annotations_coco\person_keypoints_val2017.json `
  --category-ids 1 `
  --limit 20 `
  --match-conf 0.25 `
  --match-iou 0.5 `
  --output-dir D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\onnx_fp_fn\outputs\pose_mini_coco
```

COCO `person_keypoints` 只有 1 类，`category_id=1`。默认 `--sigmas coco17`。

### 3.3 先跑自测（无模型）

```powershell
D:\anaconda_1\envs\fiftyone_env\python.exe D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\onnx_fp_fn\test_seg_pose_postprocess.py
```

覆盖：

- `class_index -> category_id` 映射；
- mask → polygon → RLE → mask IoU；
- COCO OKS 公式（完全重合、偏移 10px、无可见点）；
- YOLOv8-pose 合成输出解析；
- YOLOv8-seg 合成输出解析（mask 系数 × proto）；
- TP/FP/FN 匹配、duplicate/class_confusion/small_object 分类；
- CSV 输出。

---

## 4. 输出文件

输出目录默认为：

```text
onnx_fp_fn/outputs/seg_<ann_stem>_<model_stem>/
onnx_fp_fn/outputs/pose_<ann_stem>_<model_stem>/
```

| 文件 | 内容 |
|---|---|
| `predictions_seg_<name>.json` | 完整 COCO（`images`/`categories`/`annotations`）或裸 result 列表 |
| `predictions_pose_<name>.json` | 同上，annotation 含 `keypoints`/`num_keypoints` |
| `summary_seg_<name>.json` / `summary_pose_<name>.json` | 阈值指标、缺失图、失败图 |
| `per_image_seg_*.csv` | 逐图 GT/Pred/TP/FP/FN、P/R、错误类型 |
| `per_class_seg_*.csv` | 逐类 P/R/F1、FP/FN 类型 |
| `per_detection_seg_*.csv` | 逐预测/逐 GT：状态、类别、score、bbox、match_iou/OKS、错误类型 |

终端会同时打印：

- `COCOeval segm` 的 `AP@[.5:.95]`、`AP50`、`AP75`、small/medium/large、AR；
- 或 `COCOeval keypoints (OKS)` 的对应指标；
- 固定 `--match-conf` / `--match-iou` 下的逐类 P/R/F1；
- FP 类型分布：`background` / `class_confusion` / `duplicate` / `localization`；
- FN 类型分布：`small_object` / `missed`。

---

## 5. 接到 FiftyOne `data_check`

生成的完整 COCO JSON 可以直接作为 `data_check/main.py` 的 `--predictions-json`：

```powershell
D:\anaconda_1\envs\fiftyone_env\python.exe D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\main.py `
  --task segment `
  --dataset-yaml D:\path\to\seg_dataset.yaml `
  --split val `
  --predictions-json D:\...\outputs\seg_mini_coco\predictions_seg_yolov8s-seg.json `
  --no-launch
```

姿态把 `--task segment` 换成 `--task pose`，并加载 keypoints JSON。

---

## 6. 当前环境限制

- 本机已安装 `onnxruntime 1.31.1`、`pycocotools`、`opencv`、`numpy`；
  没有 `torch` / `ultralytics`，但这三个新脚本**不需要**它们。
- 本机目前**没有** YOLOv8-seg / YOLOv8-pose 的 ONNX 模型：

  ```text
  D:\CV_FILE\models\yolov8s.onnx                  # DeepPCB detect，6 类
  D:\CV_FILE\models\yolov8_int8_static_e2e.onnx   # DeepPCB detect，6 类
  ```

  因此本轮只完成了：

  1. 代码与 COCO JSON / COCOeval / CSV 流程；
  2. 合成数组后处理自测；
  3. 未做真实 seg/pose 模型的 mAP 验证。

- 有真实模型后，建议先用 `--limit 5` 跑通，再放开全量。
- `--category-ids` 必须与模型训练时的类别顺序一致；COCO 80 类建议显式传，
  不要依赖 `class_id == category_id`。
