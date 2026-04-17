#include "dlkernellab/cli.hpp"
#include "dlkernellab/cuda_utils.cuh"
#include "dlkernellab/gemm.hpp"
#include "dlkernellab/layer_norm.hpp"
#include "dlkernellab/random_utils.hpp"
#include "dlkernellab/softmax.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void print_device_summary() {
    int device_count = 0;
    dlk::check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count == 0) {
        throw std::runtime_error("No CUDA devices detected.");
    }

    cudaDeviceProp props{};
    dlk::check_cuda(cudaGetDeviceProperties(&props, 0), "cudaGetDeviceProperties");

    std::cout << "CUDA device: " << props.name << '\n';
    std::cout << "Compute capability: " << props.major << "." << props.minor << '\n';
    std::cout << "SM count: " << props.multiProcessorCount << '\n';
    std::cout << "Shared memory per block: " << props.sharedMemPerBlock << " bytes\n";
    std::cout << "Max threads per block: " << props.maxThreadsPerBlock << '\n';
}

double compute_gflops(int m, int n, int k, double avg_ms) {
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    return avg_ms > 0.0 ? flops / (avg_ms * 1.0e6) : 0.0;
}

double compute_melems_per_second(std::size_t elements, double avg_ms) {
    return avg_ms > 0.0 ? static_cast<double>(elements) / (avg_ms * 1.0e3) : 0.0;
}

bool verify_output(const std::vector<float>& actual, const std::vector<float>& expected) {
    constexpr float kTolerance = 1.0e-3f;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float scale = std::max(1.0f, std::fabs(expected[i]));
        if (std::fabs(actual[i] - expected[i]) > kTolerance * scale) {
            std::cerr << "Verification failed at index " << i
                      << ": expected " << expected[i]
                      << ", got " << actual[i] << '\n';
            return false;
        }
    }
    return true;
}

void run_gemm_variant(
    dlk::VariantKind variant,
    const dlk::BenchmarkOptions& options,
    const std::vector<float>& host_a,
    const std::vector<float>& host_b,
    const std::vector<float>& reference) {
    const int m = options.rows;
    const int n = options.cols;
    const int k = options.inner_dim;
    const std::size_t a_bytes = static_cast<std::size_t>(m) * k * sizeof(float);
    const std::size_t b_bytes = static_cast<std::size_t>(k) * n * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(m) * n * sizeof(float);

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    try {
        dlk::check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc(device_a)");
        dlk::check_cuda(cudaMalloc(&device_b, b_bytes), "cudaMalloc(device_b)");
        dlk::check_cuda(cudaMalloc(&device_c, c_bytes), "cudaMalloc(device_c)");

        dlk::check_cuda(cudaMemcpy(device_a, host_a.data(), a_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(device_a)");
        dlk::check_cuda(cudaMemcpy(device_b, host_b.data(), b_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(device_b)");

        const auto launch = [&]() {
            if (variant == dlk::VariantKind::kBaseline) {
                dlk::gemm::launch_baseline(device_a, device_b, device_c, m, n, k);
            } else {
                dlk::gemm::launch_tiled(device_a, device_b, device_c, m, n, k);
            }
        };

        launch();
        dlk::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        if (options.verify) {
            std::vector<float> host_output(static_cast<std::size_t>(m) * n);
            dlk::check_cuda(cudaMemcpy(host_output.data(), device_c, c_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(host_output)");
            if (!verify_output(host_output, reference)) {
                throw std::runtime_error("GEMM verification failed.");
            }
        }

        const dlk::BenchmarkSummary summary =
            dlk::run_cuda_benchmark(options.warmup_iterations, options.measured_iterations, launch);

        std::cout << "\nGEMM " << dlk::to_string(variant) << '\n';
        std::cout << "  min_ms: " << summary.min_ms << '\n';
        std::cout << "  avg_ms: " << summary.avg_ms << '\n';
        std::cout << "  max_ms: " << summary.max_ms << '\n';
        std::cout << "  gflops: " << compute_gflops(m, n, k, summary.avg_ms) << '\n';

        dlk::check_cuda(cudaFree(device_a), "cudaFree(device_a)");
        dlk::check_cuda(cudaFree(device_b), "cudaFree(device_b)");
        dlk::check_cuda(cudaFree(device_c), "cudaFree(device_c)");
    } catch (...) {
        if (device_a != nullptr) {
            cudaFree(device_a);
        }
        if (device_b != nullptr) {
            cudaFree(device_b);
        }
        if (device_c != nullptr) {
            cudaFree(device_c);
        }
        throw;
    }
}

void run_gemm_bench(const dlk::BenchmarkOptions& options) {
    const int m = options.rows;
    const int n = options.cols;
    const int k = options.inner_dim;

    std::vector<float> host_a(static_cast<std::size_t>(m) * k);
    std::vector<float> host_b(static_cast<std::size_t>(k) * n);
    std::vector<float> reference(static_cast<std::size_t>(m) * n);

    dlk::fill_uniform(host_a);
    dlk::fill_uniform(host_b);
    dlk::gemm::reference_gemm(host_a, host_b, reference, m, n, k);

    if (options.variant == dlk::VariantKind::kAll) {
        run_gemm_variant(dlk::VariantKind::kBaseline, options, host_a, host_b, reference);
        run_gemm_variant(dlk::VariantKind::kOptimized, options, host_a, host_b, reference);
        return;
    }

    run_gemm_variant(options.variant, options, host_a, host_b, reference);
}

void run_layer_norm_variant(
    dlk::VariantKind variant,
    const dlk::BenchmarkOptions& options,
    const std::vector<float>& host_input,
    const std::vector<float>& reference) {
    const int rows = options.rows;
    const int cols = options.cols;
    const std::size_t bytes = static_cast<std::size_t>(rows) * cols * sizeof(float);
    const std::size_t element_count = static_cast<std::size_t>(rows) * cols;

    float* device_input = nullptr;
    float* device_output = nullptr;
    try {
        dlk::check_cuda(cudaMalloc(&device_input, bytes), "cudaMalloc(device_input)");
        dlk::check_cuda(cudaMalloc(&device_output, bytes), "cudaMalloc(device_output)");
        dlk::check_cuda(cudaMemcpy(device_input, host_input.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy(device_input)");

        const auto launch = [&]() {
            if (variant == dlk::VariantKind::kBaseline) {
                dlk::layer_norm::launch_baseline(device_input, device_output, rows, cols, options.epsilon);
            } else {
                dlk::layer_norm::launch_optimized(device_input, device_output, rows, cols, options.epsilon);
            }
        };

        launch();
        dlk::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        if (options.verify) {
            std::vector<float> host_output(element_count);
            dlk::check_cuda(cudaMemcpy(host_output.data(), device_output, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(host_output)");
            if (!verify_output(host_output, reference)) {
                throw std::runtime_error("Layer norm verification failed.");
            }
        }

        const dlk::BenchmarkSummary summary =
            dlk::run_cuda_benchmark(options.warmup_iterations, options.measured_iterations, launch);

        std::cout << "\nLayerNorm " << dlk::to_string(variant) << '\n';
        std::cout << "  min_ms: " << summary.min_ms << '\n';
        std::cout << "  avg_ms: " << summary.avg_ms << '\n';
        std::cout << "  max_ms: " << summary.max_ms << '\n';
        std::cout << "  m_elem_per_s: " << compute_melems_per_second(element_count, summary.avg_ms) << '\n';

        dlk::check_cuda(cudaFree(device_input), "cudaFree(device_input)");
        dlk::check_cuda(cudaFree(device_output), "cudaFree(device_output)");
    } catch (...) {
        if (device_input != nullptr) {
            cudaFree(device_input);
        }
        if (device_output != nullptr) {
            cudaFree(device_output);
        }
        throw;
    }
}

void run_layer_norm_bench(const dlk::BenchmarkOptions& options) {
    const int rows = options.rows;
    const int cols = options.cols;
    std::vector<float> host_input(static_cast<std::size_t>(rows) * cols);
    std::vector<float> reference(static_cast<std::size_t>(rows) * cols);

    dlk::fill_uniform(host_input);
    dlk::layer_norm::reference_layer_norm(host_input, reference, rows, cols, options.epsilon);

    if (options.variant == dlk::VariantKind::kAll) {
        run_layer_norm_variant(dlk::VariantKind::kBaseline, options, host_input, reference);
        run_layer_norm_variant(dlk::VariantKind::kOptimized, options, host_input, reference);
        return;
    }

    run_layer_norm_variant(options.variant, options, host_input, reference);
}

void run_softmax_variant(
    dlk::VariantKind variant,
    const dlk::BenchmarkOptions& options,
    const std::vector<float>& host_input,
    const std::vector<float>& reference) {
    const int rows = options.rows;
    const int cols = options.cols;
    const std::size_t bytes = static_cast<std::size_t>(rows) * cols * sizeof(float);
    const std::size_t element_count = static_cast<std::size_t>(rows) * cols;

    float* device_input = nullptr;
    float* device_output = nullptr;
    try {
        dlk::check_cuda(cudaMalloc(&device_input, bytes), "cudaMalloc(device_input)");
        dlk::check_cuda(cudaMalloc(&device_output, bytes), "cudaMalloc(device_output)");
        dlk::check_cuda(cudaMemcpy(device_input, host_input.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy(device_input)");

        const auto launch = [&]() {
            if (variant == dlk::VariantKind::kBaseline) {
                dlk::softmax::launch_baseline(device_input, device_output, rows, cols);
            } else {
                dlk::softmax::launch_optimized(device_input, device_output, rows, cols);
            }
        };

        launch();
        dlk::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        if (options.verify) {
            std::vector<float> host_output(element_count);
            dlk::check_cuda(cudaMemcpy(host_output.data(), device_output, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(host_output)");
            if (!verify_output(host_output, reference)) {
                throw std::runtime_error("Softmax verification failed.");
            }
        }

        const dlk::BenchmarkSummary summary =
            dlk::run_cuda_benchmark(options.warmup_iterations, options.measured_iterations, launch);

        std::cout << "\nSoftmax " << dlk::to_string(variant) << '\n';
        std::cout << "  min_ms: " << summary.min_ms << '\n';
        std::cout << "  avg_ms: " << summary.avg_ms << '\n';
        std::cout << "  max_ms: " << summary.max_ms << '\n';
        std::cout << "  m_elem_per_s: " << compute_melems_per_second(element_count, summary.avg_ms) << '\n';

        dlk::check_cuda(cudaFree(device_input), "cudaFree(device_input)");
        dlk::check_cuda(cudaFree(device_output), "cudaFree(device_output)");
    } catch (...) {
        if (device_input != nullptr) {
            cudaFree(device_input);
        }
        if (device_output != nullptr) {
            cudaFree(device_output);
        }
        throw;
    }
}

void run_softmax_bench(const dlk::BenchmarkOptions& options) {
    const int rows = options.rows;
    const int cols = options.cols;
    std::vector<float> host_input(static_cast<std::size_t>(rows) * cols);
    std::vector<float> reference(static_cast<std::size_t>(rows) * cols);

    dlk::fill_uniform(host_input);
    dlk::softmax::reference_softmax(host_input, reference, rows, cols);

    if (options.variant == dlk::VariantKind::kAll) {
        run_softmax_variant(dlk::VariantKind::kBaseline, options, host_input, reference);
        run_softmax_variant(dlk::VariantKind::kOptimized, options, host_input, reference);
        return;
    }

    run_softmax_variant(options.variant, options, host_input, reference);
}

}  // namespace

int main(int argc, char** argv) {
    const dlk::BenchmarkOptions options = dlk::parse_cli(argc, argv);

    dlk::check_cuda(cudaFree(nullptr), "cudaFree");
    print_device_summary();

    std::cout << "\nRequested run\n";
    std::cout << "  kernel: " << dlk::to_string(options.kernel) << '\n';
    std::cout << "  variant: " << dlk::to_string(options.variant) << '\n';
    std::cout << "  rows: " << options.rows << '\n';
    std::cout << "  cols: " << options.cols << '\n';
    std::cout << "  inner: " << options.inner_dim << '\n';
    std::cout << "  warmup: " << options.warmup_iterations << '\n';
    std::cout << "  iters: " << options.measured_iterations << '\n';

    if (options.kernel == dlk::KernelKind::kGemm) {
        run_gemm_bench(options);
        return 0;
    }

    if (options.kernel == dlk::KernelKind::kLayerNorm) {
        run_layer_norm_bench(options);
        return 0;
    }

    if (options.kernel == dlk::KernelKind::kSoftmax) {
        run_softmax_bench(options);
        return 0;
    }

    throw std::runtime_error("Selected kernel is not implemented.");
}
