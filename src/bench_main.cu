#include "dlkernellab/benchmark.hpp"
#include "dlkernellab/cli.hpp"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

namespace {

__global__ void warmup_kernel() {}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void print_device_summary() {
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count == 0) {
        throw std::runtime_error("No CUDA devices detected.");
    }

    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props, 0), "cudaGetDeviceProperties");

    std::cout << "CUDA device: " << props.name << '\n';
    std::cout << "Compute capability: " << props.major << "." << props.minor << '\n';
    std::cout << "SM count: " << props.multiProcessorCount << '\n';
    std::cout << "Shared memory per block: " << props.sharedMemPerBlock << " bytes\n";
    std::cout << "Max threads per block: " << props.maxThreadsPerBlock << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    const dlk::BenchmarkOptions options = dlk::parse_cli(argc, argv);

    check_cuda(cudaFree(nullptr), "cudaFree");
    print_device_summary();

    std::cout << "\nRequested run\n";
    std::cout << "  kernel: " << dlk::to_string(options.kernel) << '\n';
    std::cout << "  variant: " << dlk::to_string(options.variant) << '\n';
    std::cout << "  rows: " << options.rows << '\n';
    std::cout << "  cols: " << options.cols << '\n';
    std::cout << "  inner: " << options.inner_dim << '\n';
    std::cout << "  warmup: " << options.warmup_iterations << '\n';
    std::cout << "  iters: " << options.measured_iterations << '\n';

    const auto summary = dlk::run_benchmark(
        options.warmup_iterations,
        options.measured_iterations,
        []() {
            warmup_kernel<<<1, 1>>>();
            check_cuda(cudaGetLastError(), "warmup_kernel launch");
            check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        });

    std::cout << "\nCurrent scaffold benchmark (kernel launch overhead only)\n";
    std::cout << "  min_ms: " << summary.min_ms << '\n';
    std::cout << "  avg_ms: " << summary.avg_ms << '\n';
    std::cout << "  max_ms: " << summary.max_ms << '\n';
    std::cout << "\nReal operator kernels land in the next commits.\n";
    return 0;
}
