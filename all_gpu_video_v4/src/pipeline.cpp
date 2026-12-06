#include "pipeline.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common.h"
#include "nms.h"
#include "nvtx_scope.h" // NVTX 分析打标记头文件
#include "post_large.h"
#include "tile.h"
#include <nppi_color_conversion.h>

namespace {
constexpr int kTile = 640;      // 模型固定输入
constexpr int kAnchors = 8400;
constexpr int kClasses = 6;
constexpr int kMaxDets = 300;

// 构造指定 CUDA stream 对应的 NPP 流上下文（应用自管 stream，避免用全局默认流）
NppStreamContext make_npp_stream_context(cudaStream_t stream) {
    NppStreamContext ctx{};
    ctx.hStream = stream;
    cudaGetDevice(&ctx.nCudaDeviceId);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, ctx.nCudaDeviceId);
    ctx.nMultiProcessorCount = prop.multiProcessorCount;
    ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
    ctx.nSharedMemPerBlock = (size_t)prop.sharedMemPerBlock;
    cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMajor,
                           cudaDevAttrComputeCapabilityMajor, ctx.nCudaDeviceId);
    cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMinor,
                           cudaDevAttrComputeCapabilityMinor, ctx.nCudaDeviceId);
    cudaStreamGetFlags(stream, &ctx.nStreamFlags);
    ctx.nReserved0 = 0;
    return ctx;
}
}  // namespace

Pipeline::Pipeline(const PipelineOptions& opt, SourceConfig src, std::shared_ptr<TrtEngine> engine)
    : opt_(opt), src_(std::move(src)), engine_(std::move(engine)), enc_(opt.encoder_quality) {
    CUDA_CHECK(cudaSetDevice(0));

    tile_ = 640;
    overlap_ = std::max(0, std::min(opt_.tile_overlap, tile_ - 1));
    ring_ = std::max(1, std::min(opt_.ring_size, 8));
    max_tiles_ = std::max(1, opt_.max_tiles);
    max_final_ = std::max(1, opt_.max_final_dets);
    bitstream_cap_ = (size_t)kFrameBytes + (4u << 20);

    // 四条流
    CUDA_CHECK(cudaStreamCreate(&s_dec_));
    CUDA_CHECK(cudaStreamCreate(&s_inf_));
    CUDA_CHECK(cudaStreamCreate(&s_post_));
    CUDA_CHECK(cudaStreamCreate(&s_enc_));
    npp_dec_ctx_ = make_npp_stream_context(s_dec_);   // NPP 在 s_dec_ 上做 YUV→RGB

    // 每路从共享 engine 创建自己的 execution context（engine 共享，context 独立）
    trt_ = new TensorRTE2E(engine_, opt_.conf, opt_.iou, kMaxDets);
    if (trt_->ok()) trt_->set_stream(s_inf_);
    max_batch_ = std::max(1, std::min(opt_.batch_size, trt_->max_batch()));

    // nvJPEG 编码器（Stage5 用；构造函数已按 encoder_quality 初始化）

    // 固定显存/锁页分配（1920×1080，循环内不再分配）
    slots_.resize(ring_);
    const size_t tile_floats = (size_t)3 * kTile * kTile;
    const size_t out_floats = (size_t)(kClasses + 4) * kAnchors;
    for (int i = 0; i < ring_; ++i) {
        RingSlot& s = slots_[i];
        CUDA_CHECK(cudaMallocHost(&s.h_yuv, kYuvBytes));               // 锁页 YUV420（采集线程写入）
        CUDA_CHECK(cudaMalloc(&s.d_yuv, kYuvBytes));                   // 显存 YUV420（H2D 目标）
        CUDA_CHECK(cudaMalloc(&s.d_rgb, kFrameBytes));                 // 显存 RGB（NPP YUV→RGB 输出）
        CUDA_CHECK(cudaMalloc(&s.d_batch_in, (size_t)max_tiles_ * tile_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_batch_out, (size_t)max_tiles_ * out_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_dets, (size_t)max_tiles_ * kMaxDets * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_cand, (size_t)kNmsMaxCand * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_cand_conf, (size_t)kNmsMaxCand * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_tile_count, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&s.d_tile_final_count, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&s.d_global_cand, (size_t)kNmsMaxCand * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_global_conf, (size_t)kNmsMaxCand * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_global_count, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&s.d_final, (size_t)max_final_ * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.d_final_count, sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&s.h_bitstream, bitstream_cap_));
        s.h_bitstream_cap = bitstream_cap_;
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_tiles, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_infer, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_post, cudaEventDisableTiming));
        free_slots_.push_back(i);
    }

    LOGI("[src%d] 视频流水线: ring=%d max_tiles=%d batch=%d 固定帧 %dx%d",
         src_.id, ring_, max_tiles_, max_batch_, kFrameW, kFrameH);
}

Pipeline::~Pipeline() {
    for (auto& s : slots_) {
        if (s.h_yuv) cudaFreeHost(s.h_yuv);
        if (s.d_yuv) cudaFree(s.d_yuv);
        if (s.d_rgb) cudaFree(s.d_rgb);
        if (s.d_batch_in) cudaFree(s.d_batch_in);
        if (s.d_batch_out) cudaFree(s.d_batch_out);
        if (s.d_dets) cudaFree(s.d_dets);
        if (s.d_cand) cudaFree(s.d_cand);
        if (s.d_cand_conf) cudaFree(s.d_cand_conf);
        if (s.d_tile_count) cudaFree(s.d_tile_count);
        if (s.d_tile_final_count) cudaFree(s.d_tile_final_count);
        if (s.d_global_cand) cudaFree(s.d_global_cand);
        if (s.d_global_conf) cudaFree(s.d_global_conf);
        if (s.d_global_count) cudaFree(s.d_global_count);
        if (s.d_final) cudaFree(s.d_final);
        if (s.d_final_count) cudaFree(s.d_final_count);
        if (s.h_bitstream) cudaFreeHost(s.h_bitstream);
        if (s.ev_tiles) cudaEventDestroy(s.ev_tiles);
        if (s.ev_infer) cudaEventDestroy(s.ev_infer);
        if (s.ev_post) cudaEventDestroy(s.ev_post);
    }
    if (s_dec_) cudaStreamDestroy(s_dec_);
    if (s_inf_) cudaStreamDestroy(s_inf_);
    if (s_post_) cudaStreamDestroy(s_post_);
    if (s_enc_) cudaStreamDestroy(s_enc_);
    delete trt_;
}

int Pipeline::acquire_slot() {
    std::unique_lock<std::mutex> lk(free_m_);
    free_cv_.wait(lk, [&] { return !free_slots_.empty(); });
    int slot = free_slots_.front();
    free_slots_.pop_front();
    return slot;
}

void Pipeline::release_slot(int slot) {
    { std::lock_guard<std::mutex> lk(free_m_); free_slots_.push_back(slot); }
    free_cv_.notify_one();
}

std::vector<int> Pipeline::tile_positions(int size) const {
    std::vector<int> p;
    if (size <= tile_) { p.push_back(0); return p; }
    const int stride = std::max(1, tile_ - overlap_);
    for (int x = 0; x + tile_ < size; x += stride) p.push_back(x);
    const int last = size - tile_;
    if (p.empty() || p.back() != last) p.push_back(last);
    return p;
}

// ---------------------------------------------------------------------------
// 采集线程：拉流 + FFmpeg 多线程软解码 → 锁页 YUV420（h_yuv）
// ---------------------------------------------------------------------------
// 单一路采集线程：解封装（av_read_frame）必须单线程，否则同一个源会被重复读取（v2 的 bug）。
// 解码的并行化交给 FFmpeg 内部（decode_threads 个 frame 级线程），不额外拆 decoder。
void Pipeline::capture_thread() {
    CUDA_CHECK(cudaSetDevice(0));

    VideoCapture cap;
    if (!cap.open(src_.url, opt_.decode_threads)) {
        LOGE("[src%d] 视频采集打开失败: %s", src_.id, src_.url.c_str());
        { std::lock_guard<std::mutex> lk(cap_m_); done_capture_ = true; }
        cap_cv_.notify_all();
        return;
    }
    // 帧尺寸必须匹配固定分配，否则会缓冲区溢出/数据错位：直接终止（工业代码不能只告警继续跑）。
    if (cap.width() != kFrameW || cap.height() != kFrameH) {
        LOGE("[src%d] 视频帧尺寸 %dx%d 与固定分配 %dx%d 不匹配，终止采集",
             src_.id, cap.width(), cap.height(), kFrameW, kFrameH);
        { std::lock_guard<std::mutex> lk(cap_m_); done_capture_ = true; }
        cap_cv_.notify_all();
        return;
    }

    int w = 0, h = 0;
    while (true) {
        int slot = acquire_slot();
        RingSlot& s = slots_[slot];
        bool ok;
        {
            // NVTX(埋点1）：采集 + H.264 软解码 + YUV 拷贝（CPU 侧主耗时，--trace=cuda 采不到，靠这个标记现形）
            NvtxScopedRange r("capture:decode", nvtx_color::kCapture);
            ok = cap.read(s.h_yuv, &w, &h);
        }
        if (!ok) {
            release_slot(slot);
            break;
        }
        s.capture_time = std::chrono::steady_clock::now();   // （P99采集1）帧采集时刻 = P99 延迟起点
        { std::lock_guard<std::mutex> lk(cap_m_); cap_q_.push_back(slot); }
        cap_cv_.notify_one();
    }

    { std::lock_guard<std::mutex> lk(cap_m_); done_capture_ = true; }
    cap_cv_.notify_all();
}

// ---------------------------------------------------------------------------
// Stage 1: 锁页 RGB → H2D → 切片
// ---------------------------------------------------------------------------
void Pipeline::stage1_decode_tiling() {
    CUDA_CHECK(cudaSetDevice(0));
    const size_t tile_floats = (size_t)3 * tile_ * tile_;
    const std::vector<int> xs = tile_positions(kFrameW);
    const std::vector<int> ys = tile_positions(kFrameH);
    const int nx = (int)xs.size(), ny = (int)ys.size(), total = nx * ny;

    while (true) {
        int slot;
        {
            std::unique_lock<std::mutex> lk(cap_m_);
            cap_cv_.wait(lk, [&] { return !cap_q_.empty() || done_capture_; });
            if (cap_q_.empty()) {
                if (done_capture_) break;
                continue;
            }
            slot = cap_q_.front();
            cap_q_.pop_front();
        }

        {
            // NVTX(埋点2）：Stage1 H2D + NPP YUV→RGB + 切片
            NvtxScopedRange r("stage1:tile", nvtx_color::kStage1);
            RingSlot& s = slots_[slot];
            // ① 锁页 YUV420 → 显存 YUV420（异步 H2D，数据量只有 RGB 的一半：3.1MB vs 6.2MB）
            CUDA_CHECK(cudaMemcpyAsync(s.d_yuv, s.h_yuv, kYuvBytes,
                                       cudaMemcpyHostToDevice, s_dec_));
            // ② NPP 在 GPU 上做 YUV420 → RGB（替代原来采集线程里的 CPU swscale）
            {
                const Npp8u* src[3] = {
                    (const Npp8u*)s.d_yuv,
                    (const Npp8u*)(s.d_yuv + kYuvYBytes),
                    (const Npp8u*)(s.d_yuv + kYuvYBytes + kYuvCbytes),
                };
                int src_step[3] = { kFrameW, kFrameW / 2, kFrameW / 2 };
                NppiSize roi{ kFrameW, kFrameH };
                NppStatus st = nppiYUV420ToRGB_8u_P3C3R_Ctx(
                    src, src_step, (Npp8u*)s.d_rgb, kFrameW * 3, roi, npp_dec_ctx_);
                if (st != NPP_SUCCESS) LOGE("NPP YUV->RGB 失败 (code=%d)", (int)st);
            }
            // ③ 切片
            for (int t = 0; t < total; ++t) {
                const int tx = t % nx, ty = t / nx;
                launch_tile_to_nchw(s.d_rgb, kFrameW, kFrameH, xs[tx], ys[ty],
                                    s.d_batch_in + (size_t)t * tile_floats, tile_, s_dec_);
            }
            CUDA_CHECK(cudaEventRecord(s.ev_tiles, s_dec_));
        }

        auto job = std::make_shared<Job>();
        job->slot = slot;
        job->frame_id = frame_count_.fetch_add(1);
        job->W = kFrameW;
        job->H = kFrameH;
        job->nx = nx;
        job->ny = ny;
        job->total = total;
        job->xs = xs;
        job->ys = ys;
        job->capture_time = slots_[slot].capture_time;   // （P99采集2）（P99采集1）采集时刻计入job,贯穿到 stage5 算延迟
        q_infer_.push(job);
    }
    q_infer_.push(nullptr);
}

// ---------------------------------------------------------------------------
// Stage 3: TensorRT 推理
// ---------------------------------------------------------------------------
void Pipeline::stage3_inference() {
    CUDA_CHECK(cudaSetDevice(0));
    const size_t tile_floats = (size_t)3 * tile_ * tile_;
    const size_t out_floats = (size_t)(kClasses + 4) * kAnchors;

    while (true) {
        JobPtr job;
        q_infer_.pop(job, -1);
        if (!job) { q3_.push(nullptr); break; }

        {
            // NVTX(埋点3）：Stage3 TensorRT 推理（TRT 内部已有 enqueue 标记，这里标 CPU 侧下发）
            NvtxScopedRange r("stage3:trt", nvtx_color::kStage3);
            RingSlot& s = slots_[job->slot];
            CUDA_CHECK(cudaStreamWaitEvent(s_inf_, s.ev_tiles, 0));

            bool ok = true;
            for (int base = 0; base < job->total; base += max_batch_) {
                const int n = std::min(max_batch_, job->total - base);
                if (!trt_->infer_batch(s.d_batch_in + (size_t)base * tile_floats,
                                       s.d_batch_out + (size_t)base * out_floats, n)) {
                    LOGE("infer 失败 (frame=%d)", job->frame_id);
                    ok = false;
                    break;
                }
            }
            job->failed = !ok;
            CUDA_CHECK(cudaEventRecord(s.ev_infer, s_inf_));
        }
        q3_.push(job);
    }
}

// ---------------------------------------------------------------------------
// Stage 4: 每 tile decode+NMS → 核心区聚合 → 全局 NMS
// ---------------------------------------------------------------------------
void Pipeline::stage4_postprocess() {
    CUDA_CHECK(cudaSetDevice(0));
    const size_t out_floats = (size_t)(kClasses + 4) * kAnchors;

    while (true) {
        JobPtr job;
        q3_.pop(job, -1);
        if (!job) { q4_.push(nullptr); break; }

        RingSlot& s = slots_[job->slot];
        if (job->failed) {
            CUDA_CHECK(cudaEventRecord(s.ev_post, s_post_));
            q4_.push(job);
            continue;
        }

        {
            // NVTX(埋点4）：Stage4 每 tile decode+NMS + 聚合 + 全局 NMS
            NvtxScopedRange r("stage4:nms", nvtx_color::kStage4);
            CUDA_CHECK(cudaStreamWaitEvent(s_post_, s.ev_infer, 0));

            // 每 tile decode + NMS
            for (int t = 0; t < job->total; ++t) {
                launch_yolo_postprocess(s.d_batch_out + (size_t)t * out_floats,
                                        kAnchors, kClasses, opt_.conf, opt_.iou,
                                        0, 0, tile_, tile_,
                                        s.d_cand, s.d_cand_conf,
                                        s.d_tile_count, s.d_tile_final_count,
                                        s.d_dets + (size_t)t * kMaxDets * 6,
                                        kMaxDets, s_post_);
            }

            // 聚合（tile-local → 原图坐标，核心区归属）
            CUDA_CHECK(cudaMemsetAsync(s.d_global_count, 0, sizeof(int), s_post_));
            for (int t = 0; t < job->total; ++t) {
                const int tx = t % job->nx, ty = t / job->nx;
                const float ox = (float)job->xs[tx], oy = (float)job->ys[ty];
                const float core_x0 = (tx == 0) ? 0.0f : (job->xs[tx - 1] + tile_ + job->xs[tx]) * 0.5f;
                const float core_x1 = (tx == job->nx - 1) ? (float)job->W : (job->xs[tx] + tile_ + job->xs[tx + 1]) * 0.5f;
                const float core_y0 = (ty == 0) ? 0.0f : (job->ys[ty - 1] + tile_ + job->ys[ty]) * 0.5f;
                const float core_y1 = (ty == job->ny - 1) ? (float)job->H : (job->ys[ty] + tile_ + job->ys[ty + 1]) * 0.5f;
                launch_aggregate_tile(s.d_dets + (size_t)t * kMaxDets * 6, kMaxDets,
                                      ox, oy, core_x0, core_x1, core_y0, core_y1,
                                      s.d_global_cand, s.d_global_conf,
                                      s.d_global_count, kNmsMaxCand, s_post_);
            }

            // 全局 NMS
            launch_global_nms(s.d_global_cand, s.d_global_conf, s.d_global_count,
                              kNmsMaxCand, max_final_, opt_.iou,
                              s.d_final, s.d_final_count, s_post_);

            CUDA_CHECK(cudaEventRecord(s.ev_post, s_post_));
        }
        q4_.push(job);
    }
}

// ---------------------------------------------------------------------------
// Stage 5: 画框 → nvJPEG 编码(GPU) → D2H 码流 → 落盘 + CSV
// ---------------------------------------------------------------------------
void Pipeline::stage5_encode_save() {
    CUDA_CHECK(cudaSetDevice(0));
    std::ofstream csv(src_.output_dir + "/detections.csv");
    csv << "frame_id,cls,conf,x1,y1,x2,y2\n";
    std::vector<float> h_final((size_t)max_final_ * 6);
    int h_count = 0;

    while (true) {
        JobPtr job;
        q4_.pop(job, -1);
        if (!job) break;

        RingSlot& s = slots_[job->slot];
        if (job->failed) { release_slot(job->slot); continue; }

        size_t len = 0;
        {
            // NVTX(埋点5）：Stage5 画框 + nvJPEG 编码
            NvtxScopedRange r("stage5:nvjpeg", nvtx_color::kStage5);
            CUDA_CHECK(cudaStreamWaitEvent(s_enc_, s.ev_post, 0));

            // ① 画框（在原尺寸 RGB 显存图上）
            launch_draw_large(s.d_rgb, job->W, job->H, s.d_final, s.d_final_count,
                              max_final_, opt_.draw_thickness, s_enc_);

            // ② nvJPEG 编码（GPU）→ D2H 码流到锁页 h_bitstream（内部会同步，保证码流就绪）
            if (!enc_.encode(s.d_rgb, job->W, job->H, s.h_bitstream, s.h_bitstream_cap,
                             &len, s_enc_)) {
                LOGE("nvJPEG 编码失败 (frame=%d)", job->frame_id);
                release_slot(job->slot);
                continue;
            }
        }

        // ③ 落盘：JPEG 帧（保留前 max_save_frames 帧）
        if (job->frame_id < opt_.max_save_frames) {
            char fn[512];
            std::snprintf(fn, sizeof(fn), "%s/frame_%04d.jpg",
                          src_.output_dir.c_str(), job->frame_id);
            FILE* fp = std::fopen(fn, "wb");
            if (fp) {
                std::fwrite(s.h_bitstream, 1, len, fp);
                std::fclose(fp);
                saved_.fetch_add(1);
            }
        }

        // ④ 检测结果回读 → CSV（小张量 D2H）
        CUDA_CHECK(cudaMemcpyAsync(h_final.data(), s.d_final,
                                   (size_t)max_final_ * 6 * sizeof(float),
                                   cudaMemcpyDeviceToHost, s_enc_));
        CUDA_CHECK(cudaMemcpyAsync(&h_count, s.d_final_count, sizeof(int),
                                   cudaMemcpyDeviceToHost, s_enc_));
        CUDA_CHECK(cudaStreamSynchronize(s_enc_));
        for (int i = 0; i < h_count; ++i) {
            const float* d = &h_final[i * 6];
            if (d[4] <= 0.0f) continue;
            csv << job->frame_id << "," << (int)d[5] << "," << d[4] << ","
                << (int)d[0] << "," << (int)d[1] << ","
                << (int)d[2] << "," << (int)d[3] << "\n";
        }

        // ⑤ P99 的记录端到端延迟到固定大小直方图（采集时刻 → 本帧结果处理完成）
        // 【生产部署标记 ② 已解决】steady_clock::now() 每帧约 20~50ns，可留；直方图内存有界。
        double lat_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - job->capture_time).count(); //现在时间-采集时间
        latency_hist_.add(lat_ms);// 记录 P99 延迟（ms），加入直方图统计。
        if (opt_.dump_latency_csv) latency_ms_.push_back(lat_ms);   // 分析用：逐帧记录（生产关闭）

        release_slot(job->slot);
    }
    csv.close();
}

// ---------------------------------------------------------------------------
int Pipeline::run() {
    if (!trt_ || !trt_->ok()) { LOGE("engine 加载失败"); return -1; }
    if (!enc_.ok()) { LOGE("nvJPEG 编码器未就绪"); return -1; }

    std::error_code ec;
    std::filesystem::create_directories(src_.output_dir, ec);
    LOGI("[src%d] 源: %s  输出: %s", src_.id, src_.url.c_str(), src_.output_dir.c_str());

    auto t0 = std::chrono::steady_clock::now();

    // 单采集线程（FFmpeg 内部 decode_threads 个线程并行解码）+ stage1/3/4/5
    std::thread tcap(&Pipeline::capture_thread, this);
    std::thread t1(&Pipeline::stage1_decode_tiling, this);
    std::thread t3(&Pipeline::stage3_inference, this);
    std::thread t4(&Pipeline::stage4_postprocess, this);
    std::thread t5(&Pipeline::stage5_encode_save, this);

    tcap.join();
    t1.join();
    t3.join();
    t4.join();
    t5.join();

    auto t1t = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1t - t0).count();
    LOGI("[src%d] 完成: 推理 %d 帧, 落盘 %d 帧, 用时 %.2f s, 吞吐 %.1f img/s",
         src_.id, frame_count_.load(), saved_.load(), sec,
         sec > 0 ? frame_count_.load() / sec : 0.0);
    return saved_.load();
}
