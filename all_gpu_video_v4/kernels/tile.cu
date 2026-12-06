// tile.cu — 大图切片 -> engine 输入布局。
//
// 源图由 nvJPEG 解码为交错 RGB uint8；tile 尺寸与模型输入一致（640），
// 所以这里不做缩放，只做：
//   1) 从 (x0,y0) 取 tile×tile 区域；
//   2) 越界像素填 114 灰；
//   3) RGB uint8 HWC -> RGB float32 CHW，/255。
#include "tile.h"

#include <cuda_runtime.h>

__global__ void tile_to_nchw_kernel(const unsigned char* __restrict__ src,
                                    int img_w, int img_h,
                                    int x0, int y0,
                                    float* __restrict__ dst, int tile) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tile || y >= tile) return;

    const int sx = x0 + x;
    const int sy = y0 + y;

    float r, g, b;
    if (sx < img_w && sy < img_h) {
        const unsigned char* p = src + ((size_t)sy * img_w + sx) * 3;
        r = (float)p[0];
        g = (float)p[1];
        b = (float)p[2];
    } else {
        r = g = b = 114.0f;   // 越界：与 YOLO letterbox 灰边一致
    }

    const int wh = tile * tile;
    const int idx = y * tile + x;
    const float inv255 = 1.0f / 255.0f;
    dst[(size_t)0 * wh + idx] = r * inv255;
    dst[(size_t)1 * wh + idx] = g * inv255;
    dst[(size_t)2 * wh + idx] = b * inv255;
}

void launch_tile_to_nchw(const unsigned char* d_rgb, int img_w, int img_h,
                         int x0, int y0, float* d_tile, int tile,
                         cudaStream_t stream) {
    if (!d_rgb || !d_tile || img_w <= 0 || img_h <= 0 || tile <= 0) return;

    dim3 block(32, 32);
    dim3 grid((tile + block.x - 1) / block.x,
              (tile + block.y - 1) / block.y);
    tile_to_nchw_kernel<<<grid, block, 0, stream>>>(
        d_rgb, img_w, img_h, x0, y0, d_tile, tile);
}
