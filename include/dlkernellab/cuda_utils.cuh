#pragma once

#include "dlkernellab/benchmark.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace dlk {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename Fn>
BenchmarkSummary run_cuda_benchmark(int warmup_iterations, int measured_iterations, Fn&& fn) {
    for (int i = 0; i < warmup_iterations; ++i) {
        fn();
    }
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    cudaEvent_t start{};
    cudaEvent_t stop{};
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    BenchmarkAccumulator accumulator;
    for (int i = 0; i < measured_iterations; ++i) {
        check_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
        fn();
        check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");

        float elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
        accumulator.add_sample(static_cast<double>(elapsed_ms));
    }

    check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
    return accumulator.finalize();
}

}  // namespace dlk
