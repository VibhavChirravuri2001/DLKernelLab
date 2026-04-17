#include "dlkernellab/cuda_utils.cuh"
#include "dlkernellab/layer_norm.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <vector>

namespace dlk::layer_norm {
namespace {

__global__ void layer_norm_baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int rows,
    int cols,
    float epsilon) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }

    const int offset = row * cols;
    float mean = 0.0f;
    for (int col = 0; col < cols; ++col) {
        mean += input[offset + col];
    }
    mean /= static_cast<float>(cols);

    float variance = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const float centered = input[offset + col] - mean;
        variance += centered * centered;
    }
    variance /= static_cast<float>(cols);
    const float inv_std = rsqrtf(variance + epsilon);

    for (int col = 0; col < cols; ++col) {
        output[offset + col] = (input[offset + col] - mean) * inv_std;
    }
}

__global__ void layer_norm_optimized_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int rows,
    int cols,
    float epsilon) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    extern __shared__ float shared[];
    float* sum_buffer = shared;
    float* sq_sum_buffer = shared + blockDim.x;

    const int offset = row * cols;
    float local_sum = 0.0f;
    float local_sq_sum = 0.0f;

    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        const float value = input[offset + col];
        local_sum += value;
        local_sq_sum += value * value;
    }

    sum_buffer[threadIdx.x] = local_sum;
    sq_sum_buffer[threadIdx.x] = local_sq_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sum_buffer[threadIdx.x] += sum_buffer[threadIdx.x + stride];
            sq_sum_buffer[threadIdx.x] += sq_sum_buffer[threadIdx.x + stride];
        }
        __syncthreads();
    }

    __shared__ float shared_mean;
    __shared__ float shared_inv_std;
    if (threadIdx.x == 0) {
        shared_mean = sum_buffer[0] / static_cast<float>(cols);
        const float variance = sq_sum_buffer[0] / static_cast<float>(cols) - shared_mean * shared_mean;
        shared_inv_std = rsqrtf(fmaxf(variance, 0.0f) + epsilon);
    }
    __syncthreads();

    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        output[offset + col] = (input[offset + col] - shared_mean) * shared_inv_std;
    }
}

}  // namespace

void reference_layer_norm(
    const std::vector<float>& input,
    std::vector<float>& output,
    int rows,
    int cols,
    float epsilon) {
    for (int row = 0; row < rows; ++row) {
        const int offset = row * cols;
        float mean = 0.0f;
        for (int col = 0; col < cols; ++col) {
            mean += input[offset + col];
        }
        mean /= static_cast<float>(cols);

        float variance = 0.0f;
        for (int col = 0; col < cols; ++col) {
            const float centered = input[offset + col] - mean;
            variance += centered * centered;
        }
        variance /= static_cast<float>(cols);

        const float inv_std = 1.0f / std::sqrt(variance + epsilon);
        for (int col = 0; col < cols; ++col) {
            output[offset + col] = (input[offset + col] - mean) * inv_std;
        }
    }
}

void launch_baseline(const float* input, float* output, int rows, int cols, float epsilon) {
    constexpr int kThreads = 128;
    const int blocks = (rows + kThreads - 1) / kThreads;
    layer_norm_baseline_kernel<<<blocks, kThreads>>>(input, output, rows, cols, epsilon);
    check_cuda(cudaGetLastError(), "layer_norm_baseline_kernel launch");
}

void launch_optimized(const float* input, float* output, int rows, int cols, float epsilon) {
    constexpr int kThreads = 256;
    const std::size_t shared_bytes = static_cast<std::size_t>(2 * kThreads) * sizeof(float);
    layer_norm_optimized_kernel<<<rows, kThreads, shared_bytes>>>(input, output, rows, cols, epsilon);
    check_cuda(cudaGetLastError(), "layer_norm_optimized_kernel launch");
}

}  // namespace dlk::layer_norm
