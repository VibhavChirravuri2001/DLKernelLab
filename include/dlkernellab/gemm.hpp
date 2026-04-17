#pragma once

#include <vector>

namespace dlk::gemm {

constexpr int kTileSize = 16;

void reference_gemm(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    int m,
    int n,
    int k);

void launch_baseline(const float* a, const float* b, float* c, int m, int n, int k);
void launch_tiled(const float* a, const float* b, float* c, int m, int n, int k);

}  // namespace dlk::gemm
