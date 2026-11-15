import pandas as pd

# ================= 配置区 =================
CSV_PATH = r"D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\outputs\deeppcb_segment_datacheck_val\image_class_stats_segment_val.csv"  # 替换为你的新CSV文件路径

# 筛选条件（设为 None 表示不启用该条件，所有启用条件取交集）
FILTERS = {
    # --- 基础字段 ---
    "split": "val",                # 指定数据集划分: "train" / "val" / "test"
    "class_name": "person",            # 指定类别: "open", "short", "mousebite", "spur", "copper", "pinhole"
    
    # --- 数量与面积筛选 ---
    "count_min": 1,                # 该图中该类最少实例数（找密集场景）
    "count_max": None,             # 该图中该类最多实例数
    "area_min_px_max": 500,       # 最小缺陷面积的上限（筛出含小目标的图）
    "area_max_px_min": None,       # 最大缺陷面积的下限（筛出含大目标的图）
    "area_median_px_max": None,    # 中位面积上限（比mean更稳健的小目标指标）
    
    # --- BBox 面积筛选（用于评估标注框松紧度）---
    "bbox_area_ratio_max": None,   # bbox_area / area 的最大比值（>1.5可能标注过松）
    
    # --- 宽高比筛选 ---
    "aspect_min_max": None, # 0.6,         # 最小宽高比上限（筛出含纵向细长目标的图）
    "aspect_max_min": None, # 1.5,         # 最大宽高比下限（筛出含横向扁平目标的图）
    "aspect_median_min": None,     # 中位宽高比下限
}
# ==========================================


def load_and_filter(csv_path, filters):
    df = pd.read_csv(csv_path)
    mask = pd.Series(True, index=df.index)
    
    # 基础字段精确匹配
    for col in ["split", "class_name"]:
        val = filters.get(col)
        if val is not None:
            mask &= df[col] == val
    
    # 数值范围筛选
    range_map = {
        "count_min": ("count", ">="),
        "count_max": ("count", "<="),
        "area_min_px_max": ("area_min_px", "<="),
        "area_max_px_min": ("area_max_px", ">="),
        "area_median_px_max": ("area_median_px", "<="),
        "aspect_min_max": ("aspect_min", "<="),
        "aspect_max_min": ("aspect_max", ">="),
        "aspect_median_min": ("aspect_median", ">="),
    }
    
    for filter_key, (col, op) in range_map.items():
        val = filters.get(filter_key)
        if val is not None and col in df.columns:
            if op == ">=":
                mask &= df[col] >= val
            elif op == "<=":
                mask &= df[col] <= val
    
    # BBox 面积比筛选（动态计算）
    ratio_max = filters.get("bbox_area_ratio_max")
    if ratio_max is not None and "bbox_area_mean_px" in df.columns:
        ratio = df["bbox_area_mean_px"] / df["area_mean_px"].replace(0, float('nan'))
        mask &= ratio <= ratio_max
    
    result = df[mask].copy()
    print(f"原始记录: {len(df)} 条 | 筛选后: {len(result)} 条")
    return result


if __name__ == "__main__":
    filtered = load_and_filter(CSV_PATH, FILTERS)
    
    # 输出关键信息
    display_cols = ["filepath", "class_name", "count", 
                    "area_min_px", "area_max_px", "aspect_min", "aspect_max"]
    existing_cols = [c for c in display_cols if c in filtered.columns]
    print(filtered[existing_cols].to_string(index=False))
    
    # 导出结果
    filtered.to_csv(r"D:\CV_FILE\my_FILE\CV_yolov8\fiftyone_file\data_check\使用说明\src\filtered_per_class.csv", index=False)