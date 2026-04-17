#pragma once

#include <vector>

namespace dlk::softmax {

void reference_softmax(
    const std::vector<float>& input,
    std::vector<float>& output,
    int rows,
    int cols);

void launch_baseline(const float* input, float* output, int rows, int cols);
void launch_optimized(const float* input, float* output, int rows, int cols);

}  // namespace dlk::softmax
