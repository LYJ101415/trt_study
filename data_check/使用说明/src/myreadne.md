# 1.运行以下命令将原始数据集构建为fiftyone数据集（带基础分析数据）：

## 0.1 四种最常用命令和加载已有数据集进入API界面查看命令
```powershell
# ① 只分析 YOLO 原始数据（不需要模型）.`detect` / `segment` / `pose` 三种格式
python /root/my_FILE/fiftyone_file/data_check/main.py 
--dataset-yaml D:\CV_FILE\CV_work\data\mini_coco_pose\mini_coco_pose.yaml 
--task pose 
--split val --limit 200 
--overwrite --no-launch
--dataset-name "check_data"

# ② 直接分析 COCO 标注（不需要先转 YOLO） 
python D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\main.py --task pose `
  --coco-ann D:\CV_FILE\datasets\mini_coco\annotations_coco\person_keypoints_val2017.json `
  --coco-images D:\CV_FILE\datasets\mini_coco\val2017 `
  --split val --overwrite --no-launch --limit 50
# 注意：--overwrite 会删掉同名数据集重建。加了 --limit 50 就只剩前 50 张，
# 想保留完整数据请去掉 --limit，或者换一个数据集名做小样本测试。

# ③ 用已有 COCO 预测 JSON 做 FP/FN（不需要 torch）
python D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\main.py ^
  --task detect --split val ^
  --predictions-json D:\path\to\predictions.json ^
  --no-launch

# ④ 用 YOLO 模型推理 + 评估 + FP/FN（需要 ultralytics + torch）
python D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\main.py ^
  --task detect --split val --model D:\path\to\best.pt ^
  --conf-threshold 0.25 --iou-threshold 0.5

# 5.1 已有数据集不跑直接加载看整个数据集
# validate 那行是修复 MongoDB 计数：不修的话 App 有时会显示空白网格
python -c "
import fiftyone as fo
ds = fo.load_dataset('deeppcb_pose_datacheck')
ds._sample_collection.database.command('validate', ds._sample_collection.name, full=True)
session = fo.launch_app(ds)
session.wait()
"
# 5.2 已有数据集不跑直接加载看数据集的split
python -c "
import fiftyone as fo
view = fo.load_dataset('deeppcb_pose_datacheck').match(fo.ViewField('split') == 'val')
session = fo.launch_app(view)
session.wait()
"

python -c "
import fiftyone as fo
ds = fo.load_dataset('deeppcb_pose_datacheck')
session = fo.launch_app(ds)
session.wait()
"
```
## 0.2 删除fiftyone上的创建的数据集
```powershell
# 要单独删一个数据集，用 FiftyOne 自带命令：
# 先看有哪些
D:\anaconda_1\envs\fiftyone_env\Scripts\fiftyone.exe datasets list

# 删除指定数据集
D:\anaconda_1\envs\fiftyone_env\Scripts\fiftyone.exe datasets delete deeppcb_pose_datacheck
```
## 0.3 在远程服务器上进行fiftyone分析，怎么在本地界面打开：
本地创建一个窗口，保留：
win+r-->cmd-->ssh -L 5151:127.0.0.1:5151 root@connect.nmb2.seetacloud.com -p 38932
在远程上运行即可


# 2. shaixuan.py文件是用于筛选image_class_stats_segment_val.csv的脚本：
可以根据用户指定的筛选条件对数据集进行筛选。筛选条件包括数据集划分、类别、实例数量、面积、宽高比等。用户可以根据自己的需求修改筛选条件，然后运行脚本进行筛选。

# 3. fiftyone_derived_filter.py文件是用于筛选fiftyone数据集的脚本：
当运行原始数据集分析命令后，会生成一个包含所有图片的fiftyone数据集，再运行这个文件会生成一些界面视图，然后根据字段筛选相应的图片在fiftyone界面上显示。