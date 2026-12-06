#pragma once
// post_large.h — 大图切片的后处理 GPU 入口：
//   1) 把每个 tile 的检测框加上偏移、按核心区归属，聚合到全局候选数组；
//   2) 在全局候选上做排序 + 贪心 NMS；
//   3) 在原尺寸 RGB 显存图上画框。

#include <cuda_runtime.h>

void launch_aggregate_tile(const float* d_dets, int n_dets,
                           float ox, float oy,
                           float core_x0, float core_x1,
                           float core_y0, float core_y1,
                           float* d_cand, float* d_cand_conf,
                           int* d_count, int max_cand,
                           cudaStream_t stream);

void launch_draw_large(unsigned char* d_rgb, int W, int H,
                       const float* d_dets, const int* d_count,
                       int max_dets, int thickness,
                       cudaStream_t stream);
