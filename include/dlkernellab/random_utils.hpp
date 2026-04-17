#pragma once

#include <random>
#include <vector>

namespace dlk {

inline std::mt19937 make_rng() {
    return std::mt19937(7);
}

inline void fill_uniform(std::vector<float>& values, float low = -1.0f, float high = 1.0f) {
    auto rng = make_rng();
    std::uniform_real_distribution<float> dist(low, high);
    for (float& value : values) {
        value = dist(rng);
    }
}

}  // namespace dlk
