#include "dlkernellab/cli.hpp"

#include <iostream>

int main() {
    std::cout << "DLKernelLab environment check\n";
#if defined(DLKERNELLAB_HAS_CUDA)
    std::cout << "CUDA benchmark target is enabled.\n";
#else
    std::cout << "CUDA compiler not detected in this environment.\n";
    std::cout << "You can still inspect the source tree and configure CMake.\n";
#endif

    std::cout << "\nPlanned kernels:\n";
    std::cout << "  - " << dlk::to_string(dlk::KernelKind::kGemm) << '\n';
    std::cout << "  - " << dlk::to_string(dlk::KernelKind::kLayerNorm) << '\n';
    std::cout << "  - " << dlk::to_string(dlk::KernelKind::kSoftmax) << '\n';

    std::cout << "\nBenchmark CLI preview:\n";
    dlk::print_help(std::cout);
    return 0;
}
