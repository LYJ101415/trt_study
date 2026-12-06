#pragma once
// latency_histogram.h — 固定大小流式延迟直方图（生产用，内存有界）。
//
// 目的：长时间运行也能统计 P50/P90/P99/P99.9，而不用存每帧延迟（避免内存无限增长）。
// 原理：对数分桶，O(1) 记录一帧，O(桶数) 算任意分位数。
// 使用：
//   LatencyHistogram h;                 // 默认 0.1ms ~ 2000ms，64 桶
//   h.add(45.3);                        // 每帧记录一次
//   double p99 = h.percentile(99.0);    // 随时算 P99（流式，跑多久都行）

#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

class LatencyHistogram {
public:
    // min_ms/max_ms：覆盖范围；buckets：桶数（对数等距）。
    // 默认 0.1ms ~ 2000ms、64 桶，足够覆盖本项目稳态(~45ms)与尾延迟(~200ms)。
    explicit LatencyHistogram(double min_ms = 0.1, double max_ms = 2000.0, int buckets = 64);

    void add(double ms);                 // 记录一帧延迟，O(1)
    size_t count() const { return count_; }
    double avg_ms() const;               // 平均延迟
    double percentile(double p) const;   // p ∈ [0,100]，如 50/90/99/99.9

    // 把另一个直方图合并进来（要求桶范围一致）。用于多源聚合。
    void merge(const LatencyHistogram& other);

private:
    int    bucket_of(double ms) const;   // 帧延迟 → 桶号
    double bucket_lower(int b) const;    // 第 b 桶的下边界（ms）

    double min_ms_, max_ms_;
    double log_min_, log_range_;
    int buckets_;
    std::vector<uint64_t> counts_;
    uint64_t count_ = 0;
    double sum_ms_ = 0.0;
    mutable std::mutex mtx_;   // 保护并发读写（stage5 写 + 监控线程读 percentile）
};
