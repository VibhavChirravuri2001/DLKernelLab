#pragma once

#include <chrono>
#include <functional>
#include <limits>
#include <string>

namespace dlk {

struct BenchmarkSummary {
    double min_ms = std::numeric_limits<double>::max();
    double max_ms = 0.0;
    double avg_ms = 0.0;
};

template <typename Fn>
BenchmarkSummary run_benchmark(int warmup_iterations, int measured_iterations, Fn&& fn) {
    for (int i = 0; i < warmup_iterations; ++i) {
        fn();
    }

    BenchmarkSummary summary{};
    double total_ms = 0.0;

    for (int i = 0; i < measured_iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const auto stop = std::chrono::steady_clock::now();
        const auto elapsed =
            std::chrono::duration<double, std::milli>(stop - start).count();

        summary.min_ms = elapsed < summary.min_ms ? elapsed : summary.min_ms;
        summary.max_ms = elapsed > summary.max_ms ? elapsed : summary.max_ms;
        total_ms += elapsed;
    }

    summary.avg_ms = measured_iterations > 0
        ? total_ms / static_cast<double>(measured_iterations)
        : 0.0;

    if (measured_iterations == 0) {
        summary.min_ms = 0.0;
    }

    return summary;
}

}  // namespace dlk
