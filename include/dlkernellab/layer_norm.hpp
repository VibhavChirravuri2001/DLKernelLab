#pragma once

#include <vector>

namespace dlk::layer_norm {

void reference_layer_norm(
    const std::vector<float>& input,
    std::vector<float>& output,
    int rows,
    int cols,
    float epsilon);

void launch_baseline(const float* input, float* output, int rows, int cols, float epsilon);
void launch_optimized(const float* input, float* output, int rows, int cols, float epsilon);

}  // namespace dlk::layer_norm
