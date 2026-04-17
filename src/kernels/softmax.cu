#include "dlkernellab/cuda_utils.cuh"
#include "dlkernellab/softmax.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace dlk::softmax {
namespace {

__global__ void softmax_baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int rows,
    int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }

    const int offset = row * cols;
    float row_max = input[offset];
    for (int col = 1; col < cols; ++col) {
        row_max = fmaxf(row_max, input[offset + col]);
    }

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        sum += expf(input[offset + col] - row_max);
    }

    for (int col = 0; col < cols; ++col) {
        output[offset + col] = expf(input[offset + col] - row_max) / sum;
    }
}

__global__ void softmax_optimized_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int rows,
    int cols) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    extern __shared__ float shared[];
    float* max_buffer = shared;
    float* sum_buffer = shared + blockDim.x;

    const int offset = row * cols;
    float local_max = -CUDART_INF_F;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, input[offset + col]);
    }
    max_buffer[threadIdx.x] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            max_buffer[threadIdx.x] = fmaxf(max_buffer[threadIdx.x], max_buffer[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    const float row_max = max_buffer[0];
    float local_sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        local_sum += expf(input[offset + col] - row_max);
    }
    sum_buffer[threadIdx.x] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sum_buffer[threadIdx.x] += sum_buffer[threadIdx.x + stride];
        }
        __syncthreads();
    }

    const float denom = sum_buffer[0];
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        output[offset + col] = expf(input[offset + col] - row_max) / denom;
    }
}

}  // namespace

void reference_softmax(
    const std::vector<float>& input,
    std::vector<float>& output,
    int rows,
    int cols) {
    for (int row = 0; row < rows; ++row) {
        const int offset = row * cols;
        float row_max = input[offset];
        for (int col = 1; col < cols; ++col) {
            row_max = std::max(row_max, input[offset + col]);
        }

        float sum = 0.0f;
        for (int col = 0; col < cols; ++col) {
            sum += std::exp(input[offset + col] - row_max);
        }

        for (int col = 0; col < cols; ++col) {
            output[offset + col] = std::exp(input[offset + col] - row_max) / sum;
        }
    }
}

void launch_baseline(const float* input, float* output, int rows, int cols) {
    constexpr int kThreads = 128;
    const int blocks = (rows + kThreads - 1) / kThreads;
    softmax_baseline_kernel<<<blocks, kThreads>>>(input, output, rows, cols);
    check_cuda(cudaGetLastError(), "softmax_baseline_kernel launch");
}

void launch_optimized(const float* input, float* output, int rows, int cols) {
    constexpr int kThreads = 256;
    const std::size_t shared_bytes = static_cast<std::size_t>(2 * kThreads) * sizeof(float);
    softmax_optimized_kernel<<<rows, kThreads, shared_bytes>>>(input, output, rows, cols);
    check_cuda(cudaGetLastError(), "softmax_optimized_kernel launch");
}

}  // namespace dlk::softmax
