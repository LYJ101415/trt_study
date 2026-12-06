// nms.cu — 原始 YOLOv8 engine 的 GPU 预处理/后处理。
//
// 原始 engine（yolov8_dyn_int8.engine）I/O：
//   输入  images   (B, 3, 640, 640) float32，RGB、/255、NCHW
//   输出  output0  (B, 10, 8400)    float32，通道优先：
//         out[0*N+i]..out[3*N+i] = cx,cy,w,h
//         out[(4+c)*N+i]         = 第 c 类分数
//
// 预处理：全部由 NPP 完成（letterbox + BGR->RGB + /255 + HWC->CHW），
//         本文件只保留后处理：decode + 排序 + 贪心 NMS。
#include "nms.h"

#include <cuda_runtime.h>

#define NMS_MAX_CAND 8192

// ---------------------------------------------------------------------------
// 1) decode：每个线程处理一个 anchor，找最大类别分数，过滤，cxcywh -> xyxy，
//    原子写入候选数组。
// ---------------------------------------------------------------------------
__global__ void decode_kernel(
        const float* __restrict__ out,   // (N, C+4)
        int N,                           // anchor 数 8400
        int C,                           // 类别数 6
        float conf_thresh,
        int img_x0, int img_y0, int img_x1, int img_y1,
        float* __restrict__ cand,        // [max_cand * 6]
        float* __restrict__ cand_conf,   // [max_cand]
        int* __restrict__ count,         // [1]
        int max_cand) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // 原始 engine 输出是通道优先 (4+C, N)：out[ch * N + i]
    float best = out[(size_t)4 * N + i];
    int cls = 0;
    for (int c = 1; c < C; ++c) {
        float s = out[(size_t)(4 + c) * N + i];
        if (s > best) { best = s; cls = c; }
    }
    if (best <= conf_thresh) return;

    // cxcywh -> xyxy
    float cx = out[(size_t)0 * N + i];
    float cy = out[(size_t)1 * N + i];
    float w  = out[(size_t)2 * N + i];
    float h  = out[(size_t)3 * N + i];
    float x1 = cx - 0.5f * w;
    float y1 = cy - 0.5f * h;
    float x2 = cx + 0.5f * w;
    float y2 = cy + 0.5f * h;

    // 过滤完全落在 letterbox 灰边或画布外的框（与 Python 参考实现一致）
    if (x2 <= (float)img_x0 || y2 <= (float)img_y0 ||
        x1 >= (float)img_x1 || y1 >= (float)img_y1) {
        return;
    }

    int idx = atomicAdd(count, 1);
    if (idx >= max_cand) return;   // 超出候选上限则丢弃（count 仍会增长，调用方会 clamp）

    float* d = cand + (size_t)idx * 6;
    d[0] = x1; d[1] = y1; d[2] = x2; d[3] = y2;
    d[4] = best; d[5] = (float)cls;
    cand_conf[idx] = best;
}


// ---------------------------------------------------------------------------
// 2) 排序 + 贪心 NMS：单 block 单线程。
//    候选数通常只有几个到几十个（conf 阈值过滤后），单线程足够；
//    这样不需要 thrust，也不需要把候选数拷回 host。
// ---------------------------------------------------------------------------
__global__ void nms_sort_kernel(
        const float* __restrict__ cand,       // [max_cand * 6]
        const float* __restrict__ cand_conf,  // [max_cand]
        const int* __restrict__ count,        // [1]
        int max_cand,
        int max_dets,
        float iou_thresh,
        float* __restrict__ final,            // [max_dets * 6]
        int* __restrict__ final_count) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    __shared__ int order[NMS_MAX_CAND];
    int n = *count;
    if (n > max_cand) n = max_cand;
    if (n > NMS_MAX_CAND) n = NMS_MAX_CAND;
    if (n <= 0) { *final_count = 0; return; }

    // 按置信度降序的插入排序（n 很小；n=300 时约 4.5 万次比较）
    for (int i = 0; i < n; ++i) order[i] = i;
    for (int i = 1; i < n; ++i) {
        int key = order[i];
        float kc = cand_conf[key];
        int j = i - 1;
        while (j >= 0 && cand_conf[order[j]] < kc) {
            order[j + 1] = order[j];
            --j;
        }
        order[j + 1] = key;
    }

    int cnt = 0;
    for (int i = 0; i < n && cnt < max_dets; ++i) {
        int bi = order[i];
        float ax1 = cand[bi * 6 + 0], ay1 = cand[bi * 6 + 1];
        float ax2 = cand[bi * 6 + 2], ay2 = cand[bi * 6 + 3];
        float ai = (ax2 - ax1) * (ay2 - ay1);

        bool keep = true;
        for (int j = 0; j < cnt; ++j) {
            float bx1 = final[j * 6 + 0], by1 = final[j * 6 + 1];
            float bx2 = final[j * 6 + 2], by2 = final[j * 6 + 3];

            float xx1 = fmaxf(ax1, bx1);
            float yy1 = fmaxf(ay1, by1);
            float xx2 = fminf(ax2, bx2);
            float yy2 = fminf(ay2, by2);
            float iw = fmaxf(0.f, xx2 - xx1);
            float ih = fmaxf(0.f, yy2 - yy1);
            float inter = iw * ih;
            float aj = (bx2 - bx1) * (by2 - by1);
            float iou = inter / (ai + aj - inter + 1e-9f);
            if (iou > iou_thresh) { keep = false; break; }
        }

        if (keep) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                final[cnt * 6 + k] = cand[bi * 6 + k];
            }
            ++cnt;
        }
    }
    *final_count = cnt;
}

// ---------------------------------------------------------------------------
// Host 入口：清零 -> decode -> sort+NMS，全部异步。
// ---------------------------------------------------------------------------
void launch_yolo_postprocess(const float* d_out,
                             int num_anchors, int num_classes,
                             float conf_thresh, float iou_thresh,
                             int img_x0, int img_y0, int img_x1, int img_y1,
                             float* d_cand, float* d_cand_conf,
                             int* d_count, int* d_final_count,
                             float* d_final, int max_dets,
                             cudaStream_t stream) {
    if (num_anchors <= 0 || num_classes <= 0 || max_dets <= 0) return;

    // final 的尾巴必须清零：draw/saver 用 conf<=0 判断空行
    cudaMemsetAsync(d_final, 0, (size_t)max_dets * 6 * sizeof(float), stream);
    cudaMemsetAsync(d_count, 0, sizeof(int), stream);
    cudaMemsetAsync(d_final_count, 0, sizeof(int), stream);

    const int threads = 256;
    const int blocks = (num_anchors + threads - 1) / threads;
    decode_kernel<<<blocks, threads, 0, stream>>>(
        d_out, num_anchors, num_classes, conf_thresh,
        img_x0, img_y0, img_x1, img_y1,
        d_cand, d_cand_conf, d_count, kNmsMaxCand);

    nms_sort_kernel<<<1, 1, 0, stream>>>(
        d_cand, d_cand_conf, d_count, kNmsMaxCand, max_dets,
        iou_thresh, d_final, d_final_count);
}

void launch_global_nms(const float* d_cand, const float* d_cand_conf,
                       const int* d_count,
                       int max_cand, int max_dets, float iou_thresh,
                       float* d_final, int* d_final_count,
                       cudaStream_t stream) {
    if (!d_cand || !d_cand_conf || !d_count || !d_final || !d_final_count) return;
    nms_sort_kernel<<<1, 1, 0, stream>>>(
        d_cand, d_cand_conf, d_count, max_cand, max_dets,
        iou_thresh, d_final, d_final_count);
}
