// post_large.cu — 大图切片后处理的 GPU 部分。
#include "post_large.h"

#include <cuda_runtime.h>

// 把一个 tile 的 300 个检测框（tile-local）加上偏移，按核心区归属过滤后
// 原子追加到全局候选数组。每个检测框对应一个线程。
__global__ void aggregate_tile_kernel(
        const float* __restrict__ dets, int n_dets,
        float ox, float oy,
        float core_x0, float core_x1,
        float core_y0, float core_y1,
        float* __restrict__ cand,
        float* __restrict__ cand_conf,
        int* __restrict__ count,
        int max_cand) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_dets) return;

    const float* p = dets + (size_t)k * 6;
    const float conf = p[4];
    if (conf <= 0.0f) return;

    const float x1 = p[0] + ox;
    const float y1 = p[1] + oy;
    const float x2 = p[2] + ox;
    const float y2 = p[3] + oy;
    const float cx = (x1 + x2) * 0.5f;
    const float cy = (y1 + y2) * 0.5f;

    // 只接收“框中心落在本 tile 核心区”的检测，避免跨 tile 重复
    if (cx < core_x0 || cx >= core_x1 ||
        cy < core_y0 || cy >= core_y1) {
        return;
    }

    int idx = atomicAdd(count, 1);
    if (idx >= max_cand) return;

    float* d = cand + (size_t)idx * 6;
    d[0] = x1; d[1] = y1; d[2] = x2; d[3] = y2;
    d[4] = conf; d[5] = p[5];
    cand_conf[idx] = conf;
}

// 在原尺寸 RGB 图上画框 + 类别/置信度文字。d_count 在 device 上，避免任何 D2H。
__device__ __forceinline__ void put_px_rgb(unsigned char* img, int W, int H,
                                           int x, int y, int r, int g, int b) {
    if (x < 0 || x >= W || y < 0 || y >= H) return;
    unsigned char* p = img + ((size_t)y * W + x) * 3;
    p[0] = (unsigned char)r;
    p[1] = (unsigned char)g;
    p[2] = (unsigned char)b;
}

__device__ const char kClassNames[6][12] = {
    "OPEN", "SHORT", "MOUSEBITE", "SPUR", "COPPER", "PINHOLE"
};

// 8×8 位图字体：字符集 " .%0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
// 每行 8 bit，bit7 是左侧像素。
__device__ const unsigned char kFont8x8[39][8] = {
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, // ' '
    {0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00}, // '.'
    {0x50, 0x74, 0x18, 0x6C, 0x1E, 0x0C, 0x00, 0x00}, // '%'
    {0x2C, 0x6C, 0x7C, 0x6C, 0x2C, 0x38, 0x00, 0x00}, // '0'
    {0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00}, // '1'
    {0x0C, 0x0C, 0x18, 0x18, 0x30, 0x7C, 0x00, 0x00}, // '2'
    {0x0C, 0x0C, 0x38, 0x0C, 0x0C, 0x78, 0x00, 0x00}, // '3'
    {0x1C, 0x3C, 0x6C, 0x7C, 0x0C, 0x0C, 0x00, 0x00}, // '4'
    {0x20, 0x20, 0x38, 0x0C, 0x0C, 0x78, 0x00, 0x00}, // '5'
    {0x30, 0x60, 0x7C, 0x6C, 0x2C, 0x3C, 0x00, 0x00}, // '6'
    {0x0C, 0x08, 0x18, 0x18, 0x30, 0x30, 0x00, 0x00}, // '7'
    {0x2C, 0x2C, 0x38, 0x6C, 0x6C, 0x3C, 0x00, 0x00}, // '8'
    {0x6C, 0x6C, 0x3C, 0x0C, 0x0C, 0x38, 0x00, 0x00}, // '9'
    {0x38, 0x38, 0x2C, 0x3C, 0x6C, 0x64, 0x00, 0x00}, // 'A'
    {0x6C, 0x6C, 0x7C, 0x6C, 0x6C, 0x7C, 0x00, 0x00}, // 'B'
    {0x3C, 0x60, 0x60, 0x60, 0x60, 0x3C, 0x00, 0x00}, // 'C'
    {0x6C, 0x6C, 0x6C, 0x6C, 0x6C, 0x78, 0x00, 0x00}, // 'D'
    {0x60, 0x60, 0x7C, 0x60, 0x60, 0x7C, 0x00, 0x00}, // 'E'
    {0x20, 0x20, 0x3C, 0x20, 0x20, 0x20, 0x00, 0x00}, // 'F'
    {0x34, 0x60, 0x60, 0x6C, 0x34, 0x3C, 0x00, 0x00}, // 'G'
    {0x6C, 0x6C, 0x7C, 0x6C, 0x6C, 0x6C, 0x00, 0x00}, // 'H'
    {0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00}, // 'I'
    {0x0C, 0x0C, 0x0C, 0x0C, 0x4C, 0x38, 0x00, 0x00}, // 'J'
    {0x78, 0x78, 0x78, 0x78, 0x6C, 0x6C, 0x00, 0x00}, // 'K'
    {0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00, 0x00}, // 'L'
    {0x7C, 0x7C, 0x7C, 0x7C, 0x64, 0x64, 0x00, 0x00}, // 'M'
    {0x74, 0x74, 0x7C, 0x7C, 0x6C, 0x6C, 0x00, 0x00}, // 'N'
    {0x6C, 0x6C, 0x6C, 0x6C, 0x6C, 0x38, 0x00, 0x00}, // 'O'
    {0x6C, 0x6C, 0x7C, 0x60, 0x60, 0x60, 0x00, 0x00}, // 'P'
    {0x6C, 0x6C, 0x6C, 0x6C, 0x6C, 0x38, 0x0C, 0x00}, // 'Q'
    {0x6C, 0x6C, 0x78, 0x6C, 0x6C, 0x64, 0x00, 0x00}, // 'R'
    {0x64, 0x70, 0x38, 0x0C, 0x6C, 0x3C, 0x00, 0x00}, // 'S'
    {0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00}, // 'T'
    {0x6C, 0x6C, 0x6C, 0x6C, 0x6C, 0x3C, 0x00, 0x00}, // 'U'
    {0x6C, 0x2C, 0x2C, 0x38, 0x38, 0x38, 0x00, 0x00}, // 'V'
    {0x66, 0x7C, 0x7C, 0x7C, 0x7C, 0x2C, 0x00, 0x00}, // 'W'
    {0x3C, 0x38, 0x18, 0x38, 0x3C, 0x6C, 0x00, 0x00}, // 'X'
    {0x6C, 0x38, 0x38, 0x18, 0x18, 0x18, 0x00, 0x00}, // 'Y'
    {0x0C, 0x18, 0x18, 0x30, 0x70, 0x7C, 0x00, 0x00}, // 'Z'
};

__device__ __forceinline__ int glyph_index(char c) {
    if (c == ' ') return 0;
    if (c == '.') return 1;
    if (c == '%') return 2;
    if (c >= '0' && c <= '9') return 3 + (c - '0');
    if (c >= 'A' && c <= 'Z') return 13 + (c - 'A');
    if (c >= 'a' && c <= 'z') return 13 + (c - 'a');
    return 0;
}

__device__ __forceinline__ void fill_rect_rgb(unsigned char* img, int W, int H,
                                              int x0, int y0, int x1, int y1,
                                              int r, int g, int b) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= W) x1 = W - 1;
    if (y1 >= H) y1 = H - 1;
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) put_px_rgb(img, W, H, x, y, r, g, b);
}

__device__ __forceinline__ void draw_char(unsigned char* img, int W, int H,
                                          int x, int y, char ch, int scale,
                                          int r, int g, int b) {
    const int gi = glyph_index(ch);
    for (int row = 0; row < 8; ++row) {
        const unsigned char bits = kFont8x8[gi][row];
        for (int col = 0; col < 8; ++col) {
            if (!(bits & (1u << (7 - col)))) continue;
            for (int dy = 0; dy < scale; ++dy)
                for (int dx = 0; dx < scale; ++dx)
                    put_px_rgb(img, W, H, x + col * scale + dx,
                               y + row * scale + dy, r, g, b);
        }
    }
}

__device__ __forceinline__ void draw_text(unsigned char* img, int W, int H,
                                          int x, int y, const char* text,
                                          int scale, int r, int g, int b) {
    int cx = x;
    for (int i = 0; text[i] != '\0'; ++i) {
        draw_char(img, W, H, cx, y, text[i], scale, r, g, b);
        cx += 9 * scale;
    }
}

__global__ void draw_boxes_rgb_kernel(
        unsigned char* __restrict__ img, int W, int H,
        const float* __restrict__ dets, const int* __restrict__ d_count,
        int max_dets, int thickness) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = *d_count;
    if (i >= max_dets || i >= n) return;

    const float* d = dets + (size_t)i * 6;
    if (d[4] <= 0.0f) return;

    int x1 = (int)lroundf(d[0]);
    int y1 = (int)lroundf(d[1]);
    int x2 = (int)lroundf(d[2]);
    int y2 = (int)lroundf(d[3]);
    if (x2 < x1) { int t = x1; x1 = x2; x2 = t; }
    if (y2 < y1) { int t = y1; y1 = y2; y2 = t; }
    int cls = (int)d[5];
    cls = ((cls % 6) + 6) % 6;

    static const int pal[6][3] = {
        {  0, 255,   0},   // 绿
        {255,   0,   0},   // 红
        {  0,   0, 255},   // 蓝
        {  0, 255, 255},   // 黄
        {255, 255,   0},   // 青
        {255,   0, 255},   // 品红
    };
    const int r = pal[cls][0], g = pal[cls][1], b = pal[cls][2];
    if (thickness < 1) thickness = 1;

    for (int t = 0; t < thickness; ++t) {
        for (int x = x1; x <= x2; ++x) {
            put_px_rgb(img, W, H, x, y1 + t, r, g, b);
            put_px_rgb(img, W, H, x, y2 - t, r, g, b);
        }
        for (int y = y1; y <= y2; ++y) {
            put_px_rgb(img, W, H, x1 + t, y, r, g, b);
            put_px_rgb(img, W, H, x2 - t, y, r, g, b);
        }
    }

    // —— 类别 + 置信度文字 ——
    char label[32];
    int len = 0;
    const char* name = kClassNames[cls];
    while (name[len] && len < 20) { label[len] = name[len]; ++len; }
    label[len++] = ' ';
    int pct = (int)(d[4] * 100.0f + 0.5f);
    if (pct < 0) pct = 0;
    if (pct > 99) pct = 99;
    label[len++] = '0';
    label[len++] = '.';
    label[len++] = (char)('0' + pct / 10);
    label[len++] = (char)('0' + pct % 10);
    label[len] = '\0';

    const int scale = 1;
    const int text_w = len * 9 * scale;
    const int text_h = 8 * scale;
    int tx = x1;
    if (tx + text_w + 4 >= W) tx = W - text_w - 4;
    if (tx < 0) tx = 0;
    int ty = y1 - text_h - 4;
    if (ty < 0) ty = y1 + 4;
    if (ty + text_h + 2 >= H) ty = H - text_h - 3;

    fill_rect_rgb(img, W, H, tx - 2, ty - 2, tx + text_w + 2, ty + text_h + 2,
                  r, g, b);
    const int lum = (r * 77 + g * 150 + b * 29) >> 8;
    const int tc = (lum > 140) ? 0 : 255;
    draw_text(img, W, H, tx, ty, label, scale, tc, tc, tc);
}

void launch_aggregate_tile(const float* d_dets, int n_dets,
                           float ox, float oy,
                           float core_x0, float core_x1,
                           float core_y0, float core_y1,
                           float* d_cand, float* d_cand_conf,
                           int* d_count, int max_cand,
                           cudaStream_t stream) {
    if (!d_dets || !d_cand || !d_cand_conf || !d_count || n_dets <= 0) return;
    const int threads = 256;
    const int blocks = (n_dets + threads - 1) / threads;
    aggregate_tile_kernel<<<blocks, threads, 0, stream>>>(
        d_dets, n_dets, ox, oy,
        core_x0, core_x1, core_y0, core_y1,
        d_cand, d_cand_conf, d_count, max_cand);
}

void launch_draw_large(unsigned char* d_rgb, int W, int H,
                       const float* d_dets, const int* d_count,
                       int max_dets, int thickness,
                       cudaStream_t stream) {
    if (!d_rgb || !d_dets || !d_count || W <= 0 || H <= 0) return;
    const int threads = 128;
    const int blocks = (max_dets + threads - 1) / threads;
    draw_boxes_rgb_kernel<<<blocks, threads, 0, stream>>>(
        d_rgb, W, H, d_dets, d_count, max_dets, thickness);
}
