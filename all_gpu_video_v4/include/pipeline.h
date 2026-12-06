#pragma once
// pipeline.h — 视频流 5 级全 GPU 流水线（固定显存分配）。
//
//   采集线程 × N  : 拉流 + CPU 软解码 → 锁页 YUV420（h_yuv）→ q_capture_
//   Stage1 H2D+NPP+切片 : 锁页 YUV420 → 异步 H2D → NPP YUV→RGB → 显存 RGB → tile → 连续 batch
//   Stage3 推理     : TensorRT 异步推理
//   Stage4 后处理    : 每 tile decode+NMS + 核心区聚合 + 全局 NMS + 画框
//   Stage5 编码+落盘 : nvJPEG 编码(GPU) → D2H 码流 → 落盘 JPEG 帧序列
//
// 显存/锁页全部预分配（固定 1920×1080），循环内不 cudaMalloc/cudaFree。

#include <atomic> // 提供原子操作类型（std::atomic）和无锁同步原语;	
                // 无锁标志位、计数器、状态标记（如 ready、stop），避免轻量级竞争时引入 mutex 开销
#include <chrono> // 时间库：时钟、时间点、时长	超时等待（condition_variable::wait_for）、性能计时、帧率控制、定时任务.
#include <condition_variable> // 条件变量（std::condition_variable）	线程间事件通知的核心机制。
            // 对应 nsys 报告中占 44.8% 的 pthread_cond_wait，用于生产者-消费者队列的阻塞等待与唤醒
#include <cuda_runtime.h>
#include <deque> // 双端队列容器,常用作 线程安全的任务/帧缓冲队列 底层存储，支持两端高效插入删除，适合滑动窗口或环形缓冲.
#include <memory> // 智能指针（unique_ptr/shared_ptr）,自动管理 GPU/CPU 资源生命周期，避免手动 new/delete 导致的内存泄漏，尤其在多线程共享资源时.
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "config.h"
#include "latency_histogram.h" // P99 相关头文件
#include "nvjpeg_encoder.h"
#include "tensorrt_e2e.h"
#include "video_capture.h"
#include <nppdefs.h>

// 固定视频帧尺寸（显存/锁页全部按此预分配）
constexpr int kFrameW = 1920;
constexpr int kFrameH = 1080;
constexpr size_t kYuvYBytes  = (size_t)kFrameW * kFrameH;       // Y 平面字节
constexpr size_t kYuvCbytes  = (size_t)kFrameW * kFrameH / 4;   // U/V 平面各字节
constexpr size_t kYuvBytes   = kYuvYBytes + 2 * kYuvCbytes;     // YUV420 总 = W*H*3/2
constexpr size_t kFrameBytes = (size_t)kFrameW * kFrameH * 3;   // RGB 总（d_rgb 用）

struct Job {
    int slot = 0;
    int frame_id = 0;        // 帧号（输出文件名用）
    int W = 0, H = 0;
    int nx = 0, ny = 0;
    int total = 0;
    std::vector<int> xs, ys;
    bool failed = false;
    std::chrono::steady_clock::time_point capture_time{};  // P99分析：帧采集时刻（P99 延迟起点）
};
using JobPtr = std::shared_ptr<Job>;

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t cap) : cap_(cap ? cap : 1) {}
    void push(T v) {
        std::unique_lock<std::mutex> lk(m_);
        not_full_.wait(lk, [&] { return q_.size() < cap_; });
        q_.push_back(std::move(v));
        not_empty_.notify_one();
    }
    bool pop(T& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(m_);
        if (timeout_ms < 0) {
            not_empty_.wait(lk, [&] { return !q_.empty(); });
        } else if (!not_empty_.wait_for(
                       lk, std::chrono::milliseconds(timeout_ms),
                       [&] { return !q_.empty(); })) {
            return false;
        }
        out = std::move(q_.front());
        q_.pop_front();
        not_full_.notify_one();
        return true;
    }
private:
    size_t cap_;
    std::deque<T> q_;
    std::mutex m_;
    std::condition_variable not_empty_, not_full_;
};

// 一个 in-flight 帧的全部显存/锁页资源（预分配，循环内不分配）。
struct RingSlot {
    unsigned char* h_yuv = nullptr;       // 锁页 YUV420（采集线程写入，W*H*3/2）
    unsigned char* d_yuv = nullptr;       // 显存 YUV420（H2D 目标）
    unsigned char* d_rgb = nullptr;       // 显存 RGB（NPP YUV→RGB 输出，画框也在这张图上）

    float* d_batch_in = nullptr;          // max_tiles × 3×640×640
    float* d_batch_out = nullptr;         // max_tiles × 10×8400
    float* d_dets = nullptr;              // max_tiles × 300×6

    float* d_cand = nullptr;
    float* d_cand_conf = nullptr;
    int* d_tile_count = nullptr;
    int* d_tile_final_count = nullptr;

    float* d_global_cand = nullptr;
    float* d_global_conf = nullptr;
    int* d_global_count = nullptr;
    float* d_final = nullptr;
    int* d_final_count = nullptr;

    unsigned char* h_bitstream = nullptr; // nvJPEG 码流（锁页主机）
    size_t h_bitstream_cap = 0;

    // steady_clock：保证单调递增，不受 NTP 同步、用户手动修改系统时间、夏令时切换等影响。两次采样的差值永远 ≥ 0，适合计算耗时、帧间隔、延迟。
    // system_clock：对应墙上时钟（wall clock），可被外部调整，可能出现时间回退，导致 t2 - t1 < 0 的异常结果。仅适用于需要与人类可读时间对齐的场景（如日志时间戳）。
    std::chrono::steady_clock::time_point capture_time{};  // P99分析：帧采集时刻（采集线程写，stage1 读入 Job）

    cudaEvent_t ev_tiles = nullptr;
    cudaEvent_t ev_infer = nullptr;
    cudaEvent_t ev_post = nullptr;
};

class Pipeline {
public:
    // opt: 全局配置（engine 路径、阈值、切片、批等）
    // src: 本路源（url + 输出目录 + 编号）
    // engine: 全局共享的 TRT engine（多路复用，本类只持有引用）
    Pipeline(const PipelineOptions& opt, SourceConfig src, std::shared_ptr<TrtEngine> engine);
    ~Pipeline();

    int run();   // 阻塞运行本路直到流结束；返回落盘帧数

    // 运行结束后供 Supervisor 读取统计
    int source_id() const { return src_.id; } //多源多进程使用
    const std::string& url() const { return src_.url; } //多源多进程使用
    int frame_count() const { return frame_count_.load(); } // 帧号
    int saved() const { return saved_.load(); } // 图片数
    // P99 延迟直方图（ms）外部接口函数。
    const LatencyHistogram& latency_histogram() const { return latency_hist_; }
    // 逐帧延迟（dump_latency_csv=1 时才有数据），供 Supervisor 落盘 CSV 分析长尾。
    const std::vector<double>& latency_ms() const { return latency_ms_; }

private:
    void capture_thread();          // 拉流 + FFmpeg 多线程软解码 → 锁页 YUV420
    void stage1_decode_tiling();    // H2D + NPP YUV→RGB + 切片
    void stage3_inference();        // TRT
    void stage4_postprocess();      // NMS + 聚合 + 画框
    void stage5_encode_save();      // nvJPEG 编码 + 落盘

    int acquire_slot();
    void release_slot(int slot);
    std::vector<int> tile_positions(int size) const;

    PipelineOptions opt_;
    SourceConfig src_;
    std::shared_ptr<TrtEngine> engine_;
    TensorRTE2E* trt_ = nullptr;
    NvJpegEncoder enc_;

    // P99 记录固定大小流式直方图：内存有界（64 桶×8B=512B），
    //   跑多久都不涨；P50/P90/P99/P99.9 从桶计数算，不用存每帧。
    LatencyHistogram latency_hist_;   // 每帧端到端延迟直方图（stage5 单线程写）
    // 逐帧延迟（仅 opt_.dump_latency_csv=1 时记录，供"长尾定位"分析；生产关掉省内存）
    std::vector<double> latency_ms_;

    cudaStream_t s_dec_ = nullptr;   // H2D + NPP YUV→RGB + 切片
    cudaStream_t s_inf_ = nullptr;   // 推理
    cudaStream_t s_post_ = nullptr;  // 后处理
    cudaStream_t s_enc_ = nullptr;   // 编码
    NppStreamContext npp_dec_ctx_{}; // s_dec_ 对应的 NPP 流上下文（stage1 YUV→RGB 用）

    int tile_ = 640;
    int overlap_ = 160;
    int max_batch_ = 1;
    int max_tiles_ = 16;
    int ring_ = 3;
    int max_final_ = 300;
    size_t bitstream_cap_ = 0;

    std::vector<RingSlot> slots_;

    std::mutex free_m_;
    std::condition_variable free_cv_;
    std::deque<int> free_slots_;

    // 采集完成（锁页 YUV420 就绪）→ stage1
    std::deque<int> cap_q_;
    std::mutex cap_m_;
    std::condition_variable cap_cv_;
    bool done_capture_ = false;   // 单采集线程读完（解封装线程唯一，无并发写）

    BoundedQueue<JobPtr> q_infer_{8};
    BoundedQueue<JobPtr> q3_{8};
    BoundedQueue<JobPtr> q4_{8};

    std::atomic<int> saved_{0};
    std::atomic<int> frame_count_{0};
};
