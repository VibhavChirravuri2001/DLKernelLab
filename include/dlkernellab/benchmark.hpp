#pragma once

#include <chrono>
#include <limits>
#include <string>

namespace dlk {

struct BenchmarkSummary {
    double min_ms = std::numeric_limits<double>::max();
    double max_ms = 0.0;
    double avg_ms = 0.0;
};

class BenchmarkAccumulator {
public:
    void add_sample(double elapsed_ms) {
        summary_.min_ms = elapsed_ms < summary_.min_ms ? elapsed_ms : summary_.min_ms;
        summary_.max_ms = elapsed_ms > summary_.max_ms ? elapsed_ms : summary_.max_ms;
        total_ms_ += elapsed_ms;
        ++sample_count_;
    }

    BenchmarkSummary finalize() const {
        BenchmarkSummary summary = summary_;
        if (sample_count_ == 0) {
            summary.min_ms = 0.0;
            summary.avg_ms = 0.0;
            return summary;
        }
        summary.avg_ms = total_ms_ / static_cast<double>(sample_count_);
        return summary;
    }

private:
    BenchmarkSummary summary_{};
    double total_ms_ = 0.0;
    int sample_count_ = 0;
};

template <typename Fn>
BenchmarkSummary run_benchmark(int warmup_iterations, int measured_iterations, Fn&& fn) {
    for (int i = 0; i < warmup_iterations; ++i) {
        fn();
    }

    BenchmarkAccumulator accumulator;

    for (int i = 0; i < measured_iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const auto stop = std::chrono::steady_clock::now();
        const auto elapsed =
            std::chrono::duration<double, std::milli>(stop - start).count();

        accumulator.add_sample(elapsed);
    }

    return accumulator.finalize();
}

}  // namespace dlk
