#include "dlkernellab/cuda_utils.cuh"
#include "dlkernellab/gemm.hpp"

#include <cuda_runtime.h>

#include <vector>

namespace dlk::gemm {
namespace {

__global__ void gemm_baseline_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        sum += a[row * k + inner] * b[inner * n + col];
    }
    c[row * n + col] = sum;
}

__global__ void gemm_tiled_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ float tile_a[kTileSize][kTileSize];
    __shared__ float tile_b[kTileSize][kTileSize];

    const int row = blockIdx.y * kTileSize + threadIdx.y;
    const int col = blockIdx.x * kTileSize + threadIdx.x;

    float sum = 0.0f;
    const int tiles = (k + kTileSize - 1) / kTileSize;

    for (int tile = 0; tile < tiles; ++tile) {
        const int tiled_col = tile * kTileSize + threadIdx.x;
        const int tiled_row = tile * kTileSize + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && tiled_col < k) ? a[row * k + tiled_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (tiled_row < k && col < n) ? b[tiled_row * n + col] : 0.0f;

        __syncthreads();

        for (int inner = 0; inner < kTileSize; ++inner) {
            sum += tile_a[threadIdx.y][inner] * tile_b[inner][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

}  // namespace

void reference_gemm(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    int m,
    int n,
    int k) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int inner = 0; inner < k; ++inner) {
                sum += a[row * k + inner] * b[inner * n + col];
            }
            c[row * n + col] = sum;
        }
    }
}

void launch_baseline(const float* a, const float* b, float* c, int m, int n, int k) {
    constexpr int kBlockX = 16;
    constexpr int kBlockY = 16;
    const dim3 block(kBlockX, kBlockY);
    const dim3 grid((n + kBlockX - 1) / kBlockX, (m + kBlockY - 1) / kBlockY);
    gemm_baseline_kernel<<<grid, block>>>(a, b, c, m, n, k);
    check_cuda(cudaGetLastError(), "gemm_baseline_kernel launch");
}

void launch_tiled(const float* a, const float* b, float* c, int m, int n, int k) {
    const dim3 block(kTileSize, kTileSize);
    const dim3 grid((n + kTileSize - 1) / kTileSize, (m + kTileSize - 1) / kTileSize);
    gemm_tiled_kernel<<<grid, block>>>(a, b, c, m, n, k);
    check_cuda(cudaGetLastError(), "gemm_tiled_kernel launch");
}

}  // namespace dlk::gemm
