#include "supervisor.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <thread>

#include "common.h"
#include "pipeline.h"

Supervisor::Supervisor(const PipelineOptions& opt) : opt_(opt) {
    // ① 加载共享 engine（一次）。多路复用同一 ICudaEngine，各路的 IExecutionContext 由 Pipeline 各自创建。
    engine_ = std::make_shared<TrtEngine>(opt_.engine_path);
    if (!engine_->ok()) {
        LOGE("共享 engine 加载失败: %s", opt_.engine_path.c_str());
        return;
    }

    // ② 解析源列表：sources（逗号分隔）优先，为空回退单源 video_source（兼容旧配置）。
    std::vector<std::string> urls = opt_.sources;
    if (urls.empty() && !opt_.video_source.empty()) urls.push_back(opt_.video_source);

    for (size_t i = 0; i < urls.size(); ++i) {
        SourceConfig sc;
        sc.id = (int)i;
        sc.url = urls[i];
        sc.output_dir = opt_.output_dir + "/src_" + std::to_string(i);  // 每路独立输出目录
        sources_.push_back(std::move(sc));
    }
}

Supervisor::~Supervisor() = default;

int Supervisor::run() {
    if (!engine_ || !engine_->ok()) { LOGE("engine 未就绪"); return -1; }
    if (sources_.empty()) { LOGE("没有配置任何源（sources 与 video_source 均为空）"); return -1; }

    LOGI("启动 %zu 路源（共享 engine）", sources_.size());

    // 每路一个 Pipeline，各跑一个线程；Pipeline 对象在堆上（vector 重分配不影响其地址）。
    std::vector<std::unique_ptr<Pipeline>> pipes;
    std::vector<std::thread> threads;
    pipes.reserve(sources_.size());
    threads.reserve(sources_.size());
    for (auto& src : sources_) {
        auto p = std::make_unique<Pipeline>(opt_, src, engine_);
        Pipeline* raw = p.get();
        pipes.push_back(std::move(p));
        threads.emplace_back([raw] { raw->run(); });
    }

    // 周期性监控：运行中打印总吞吐 + 每路 P50/P99（监控线程只读，直方图已加锁线程安全）：
    // 定义一个原子布尔变量 monitor_running，初始值为 true。作用：作为监控线程的安全停止信号。
    // 由于该变量会被主线程写入、监控线程读取（跨线程访问），必须使用 std::atomic 保证可见性和无数据竞争。
    // 相比 std::mutex + 普通 bool，原子操作在此场景下开销更低，适合高频检查的标志位。
    std::atomic<bool> monitor_running{true};

    // 声明一个 std::thread 对象 monitor(用于监控），但此时并未启动任何线程（默认构造，处于 non-joinable 状态）。
    // 这是为了配合后面的条件判断：只有当用户配置了监控间隔时，才真正创建线程。避免不必要的资源分配
    std::thread monitor;

    // 仅当配置的监控间隔大于 0 时才启用监控功能。若设为 0 或负数，则完全跳过监控线程的创建，实现零开销禁用。这是一种常见的"按需启用"设计模式。
    if (opt_.monitor_interval_sec > 0) {
        // 在主线程中记录监控起始时间点 t0（注意：这行在 std::thread 构造之前执行）。
        // 使用 steady_clock 而非 system_clock，确保后续计算的吞吐量不受系统时间调整影响。
        // t0 通过 lambda 捕获被监控线程引用，作为整个监控周期的时间基准。
        auto t0 = std::chrono::steady_clock::now();

        // 创建新线程并将 lambda 赋值给 monitor 对象，此刻线程正式启动。
        monitor = std::thread([&] {
            while (monitor_running) {
                std::this_thread::sleep_for(std::chrono::seconds(opt_.monitor_interval_sec));
                if (!monitor_running) break;
                int total = 0;
                for (auto& p : pipes) total += p->frame_count();
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                LOGI("[monitor] 总帧=%d 吞吐=%.1f img/s", total, sec > 0 ? total / sec : 0.0);
                for (auto& p : pipes) {
                    const auto& h = p->latency_histogram();
                    LOGI("[monitor][src%d] 帧=%d P50=%.2fms P99=%.2fms",
                         p->source_id(), p->frame_count(), h.percentile(50.0), h.percentile(99.0));
                }
            }
        });
    }

    // 等所有路结束（文件跑完到 EOF；RTSP 断开即结束，重连逻辑留给接真实摄像头时加）
    for (auto& t : threads) t.join();

    monitor_running = false; // 通知监控线程退出循环。
    if (monitor.joinable()) monitor.join();

    // ③ P99 延迟记录汇总：每路 + 聚合（用固定大小直方图算分位数，内存有界）
    int total_frames = 0;
    int total_saved = 0;
    LatencyHistogram agg_hist;   // 聚合直方图（合并各路桶计数）
    for (auto& p : pipes) {
        int fc = p->frame_count();
        total_frames += fc;
        total_saved += p->saved();
        const auto& hist = p->latency_histogram();
        agg_hist.merge(hist);

        LOGI("[src%d] url=%s | 帧=%d 落盘=%d | P50=%.2fms P90=%.2fms P99=%.2fms P99.9=%.2fms",
             p->source_id(), p->url().c_str(), fc, p->saved(),
             hist.percentile(50.0), hist.percentile(90.0),
             hist.percentile(99.0), hist.percentile(99.9));
   
        if (opt_.dump_latency_csv && !p->latency_ms().empty()) {
        std::string csv_path = opt_.output_dir + "/src_" + std::to_string(p->source_id()) + "/latency.csv";
        std::ofstream lf(csv_path);
        lf << "frame_index,latency_ms\n";
        for (size_t i = 0; i < p->latency_ms().size(); ++i)
            lf << i << "," << p->latency_ms()[i] << "\n";
        LOGI("逐帧延迟已落盘: %s (%zu 帧)", csv_path.c_str(), p->latency_ms().size());
        }
    }

    LOGI("====== 汇总: 总帧=%d 总落盘=%d | 聚合延迟 P50=%.2fms P90=%.2fms P99=%.2fms P99.9=%.2fms ======",
         total_frames, total_saved,
         agg_hist.percentile(50.0), agg_hist.percentile(90.0),
         agg_hist.percentile(99.0), agg_hist.percentile(99.9));
    return total_frames;
}
