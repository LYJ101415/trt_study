#pragma once
// nms.h — 无 NMS engine 的 GPU 后处理入口（decode + 排序 + 贪心 NMS）。
//
// 这里只放 **普通 C++ 声明**，由 g++ 编译的 pipeline.cpp 调用；
// 真正的 __global__ kernel 和 thrust/排序逻辑都在 kernels/nms.cu 里，
// 由 nvcc 编译。这样 pipeline.cpp 不需要 nvcc，也不会因为
// “__global__ / thrust 在 host 编译器下不可用”而编译失败。

#include <cuda_runtime.h>

// 候选框缓冲上限（decode 阶段按置信度过滤后，最多保留多少个候选）。
// 必须与 pipeline.cpp 中的分配大小一致。
constexpr int kNmsMaxCand = 8192;

// 对单张图的 engine 输出做后处理，全部异步提交到 stream（不做 host 同步）。
//
//   d_out        : 原始 YOLOv8 engine 输出，通道优先 (4+num_classes, num_anchors)，
//                  out[ch * num_anchors + i]；ch=0..3 为 cx,cy,w,h，
//                  ch=4+c 为第 c 类分数
//   num_anchors  : 8400
//   num_classes  : 6
//   conf_thresh  : 置信度阈值
//   iou_thresh   : NMS IoU 阈值
//   img_x0/y0/x1/y1 : letterbox 内容区在 640 画布中的范围（用于过滤灰边里的框）
//   d_cand       : 候选框缓冲 [kNmsMaxCand * 6]
//   d_cand_conf  : 候选框置信度 [kNmsMaxCand]
//   d_count      : 候选框计数 [1]
//   d_final_count: NMS 后框数 [1]
//   d_final      : 最终框 [max_dets * 6]，函数内部会先清零，conf<=0 的行视为空
//
// 输出 d_final 的格式与 draw_boxes_bgr / saver 的约定一致：
//   [x1, y1, x2, y2, conf, cls]
void launch_yolo_postprocess(const float* d_out,
                             int num_anchors, int num_classes,
                             float conf_thresh, float iou_thresh,
                             int img_x0, int img_y0, int img_x1, int img_y1,
                             float* d_cand, float* d_cand_conf,
                             int* d_count, int* d_final_count,
                             float* d_final, int max_dets,
                             cudaStream_t stream);

// 对“已经加上 tile 偏移、并做过核心区归属”的全局候选框做排序 + 贪心 NMS。
// d_cand/d_cand_conf/d_count 由 aggregate_tile 内核填充；d_final 输出全局框。
void launch_global_nms(const float* d_cand, const float* d_cand_conf,
                       const int* d_count,
                       int max_cand, int max_dets, float iou_thresh,
                       float* d_final, int* d_final_count,
                       cudaStream_t stream);