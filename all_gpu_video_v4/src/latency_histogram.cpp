#include "latency_histogram.h"

LatencyHistogram::LatencyHistogram(double min_ms, double max_ms, int buckets)
    : min_ms_(min_ms), max_ms_(max_ms), buckets_(buckets), counts_(buckets, 0) {
    log_min_ = std::log(min_ms_);
    log_range_ = std::log(max_ms_) - log_min_;
}

int LatencyHistogram::bucket_of(double ms) const {
    if (ms <= min_ms_) return 0;
    if (ms >= max_ms_) return buckets_ - 1;
    double ratio = (std::log(ms) - log_min_) / log_range_;
    int b = (int)(ratio * buckets_);
    if (b < 0) b = 0;
    if (b >= buckets_) b = buckets_ - 1;
    return b;
}

double LatencyHistogram::bucket_lower(int b) const {
    return std::exp(log_min_ + log_range_ * (double)b / buckets_);
}

void LatencyHistogram::add(double ms) {
    std::lock_guard<std::mutex> lk(mtx_);
    ++counts_[bucket_of(ms)];
    ++count_;
    sum_ms_ += ms;
}

double LatencyHistogram::avg_ms() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return count_ ? sum_ms_ / count_ : 0.0;
}

double LatencyHistogram::percentile(double p) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (count_ == 0) return 0.0;
    double rank = p / 100.0 * count_;   // 目标排名（第 rank 个样本）
    uint64_t cum = 0;
    for (int b = 0; b < buckets_; ++b) {
        uint64_t before = cum;          // 本桶之前的累计
        cum += counts_[b];
        if ((double)cum >= rank && counts_[b] > 0) {
            double lo = bucket_lower(b);
            double hi = (b + 1 < buckets_) ? bucket_lower(b + 1) : max_ms_;
            double frac = (rank - (double)before) / (double)counts_[b];
            return lo + frac * (hi - lo);   // 桶内线性插值
        }
    }
    return max_ms_;
}

void LatencyHistogram::merge(const LatencyHistogram& o) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::lock_guard<std::mutex> lk_o(o.mtx_);
    for (int b = 0; b < buckets_; ++b) counts_[b] += o.counts_[b];
    count_ += o.count_;
    sum_ms_ += o.sum_ms_;
}
