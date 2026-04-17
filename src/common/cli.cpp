#include "dlkernellab/cli.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace dlk {
namespace {

KernelKind parse_kernel(const std::string& value) {
    if (value == "gemm") {
        return KernelKind::kGemm;
    }
    if (value == "layer_norm") {
        return KernelKind::kLayerNorm;
    }
    if (value == "softmax") {
        return KernelKind::kSoftmax;
    }
    throw std::invalid_argument("Unsupported kernel: " + value);
}

VariantKind parse_variant(const std::string& value) {
    if (value == "baseline") {
        return VariantKind::kBaseline;
    }
    if (value == "optimized") {
        return VariantKind::kOptimized;
    }
    if (value == "all") {
        return VariantKind::kAll;
    }
    throw std::invalid_argument("Unsupported variant: " + value);
}

int parse_int_flag(const std::string& flag, int argc, char** argv, int& index) {
    if (index + 1 >= argc) {
        throw std::invalid_argument("Missing value for flag " + flag);
    }
    return std::stoi(argv[++index]);
}

float parse_float_flag(const std::string& flag, int argc, char** argv, int& index) {
    if (index + 1 >= argc) {
        throw std::invalid_argument("Missing value for flag " + flag);
    }
    return std::stof(argv[++index]);
}

}  // namespace

BenchmarkOptions parse_cli(int argc, char** argv) {
    BenchmarkOptions options;

    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            print_help(std::cout);
            std::exit(0);
        }
        if (flag == "--kernel") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for flag " + flag);
            }
            options.kernel = parse_kernel(argv[++i]);
            continue;
        }
        if (flag == "--variant") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for flag " + flag);
            }
            options.variant = parse_variant(argv[++i]);
            continue;
        }
        if (flag == "--warmup") {
            options.warmup_iterations = parse_int_flag(flag, argc, argv, i);
            continue;
        }
        if (flag == "--iters") {
            options.measured_iterations = parse_int_flag(flag, argc, argv, i);
            continue;
        }
        if (flag == "--rows") {
            options.rows = parse_int_flag(flag, argc, argv, i);
            continue;
        }
        if (flag == "--cols") {
            options.cols = parse_int_flag(flag, argc, argv, i);
            continue;
        }
        if (flag == "--inner") {
            options.inner_dim = parse_int_flag(flag, argc, argv, i);
            continue;
        }
        if (flag == "--epsilon") {
            options.epsilon = parse_float_flag(flag, argc, argv, i);
            continue;
        }
        if (flag == "--no-verify") {
            options.verify = false;
            continue;
        }
        throw std::invalid_argument("Unknown flag: " + flag);
    }

    return options;
}

void print_help(std::ostream& os) {
    os << "DLKernelLab benchmark options\n"
          "  --kernel <gemm|layer_norm|softmax>\n"
          "  --variant <baseline|optimized|all>\n"
          "  --warmup <count>\n"
          "  --iters <count>\n"
          "  --rows <value>\n"
          "  --cols <value>\n"
          "  --inner <value>\n"
          "  --epsilon <value>\n"
          "  --no-verify\n";
}

std::string to_string(KernelKind kernel) {
    switch (kernel) {
        case KernelKind::kGemm:
            return "gemm";
        case KernelKind::kLayerNorm:
            return "layer_norm";
        case KernelKind::kSoftmax:
            return "softmax";
    }
    return "unknown";
}

std::string to_string(VariantKind variant) {
    switch (variant) {
        case VariantKind::kBaseline:
            return "baseline";
        case VariantKind::kOptimized:
            return "optimized";
        case VariantKind::kAll:
            return "all";
    }
    return "unknown";
}

}  // namespace dlk
