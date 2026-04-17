#pragma once

#include <iosfwd>
#include <string>
#include <vector>

namespace dlk {

enum class KernelKind {
    kGemm,
    kLayerNorm,
    kSoftmax,
};

enum class VariantKind {
    kBaseline,
    kOptimized,
    kAll,
};

struct BenchmarkOptions {
    KernelKind kernel = KernelKind::kGemm;
    VariantKind variant = VariantKind::kBaseline;
    int warmup_iterations = 5;
    int measured_iterations = 25;
    int rows = 1024;
    int cols = 1024;
    int inner_dim = 1024;
    float epsilon = 1.0e-5f;
    bool verify = true;
};

BenchmarkOptions parse_cli(int argc, char** argv);
void print_help(std::ostream& os);
std::string to_string(KernelKind kernel);
std::string to_string(VariantKind variant);

}  // namespace dlk
