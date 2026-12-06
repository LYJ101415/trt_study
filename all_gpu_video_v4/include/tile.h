#pragma once
// tile.h — 从 nvJPEG 解码的 RGB 大图中切出一个 tile，并转成 engine 需要的
//          RGB float32 NCHW /255 布局。

#include <cuda_runtime.h>

// d_rgb  : 整图 RGB uint8 交错（NVJPEG_OUTPUT_RGBI），W*H*3
// (x0,y0): 当前 tile 左上角在原图中的坐标
// d_tile : 输出，3*tile*tile 个 float（RGB 三个平面）
// 越界像素用 114 灰填充，与 letterbox 的灰边一致。
void launch_tile_to_nchw(const unsigned char* d_rgb, int img_w, int img_h,
                         int x0, int y0, float* d_tile, int tile,
                         cudaStream_t stream);
