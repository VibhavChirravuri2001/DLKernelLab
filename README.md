# DLKernelLab

DLKernelLab is a focused CUDA kernel optimization lab for a small set of
deep-learning-style operators. The project is built around a simple workflow:

1. implement a correct baseline kernel,
2. measure it with lightweight timing and Nsight Compute,
3. optimize one bottleneck at a time,
4. document the before/after behavior with evidence.

The goal is not to build a production kernel library. The goal is to show
measured engineering work on kernels that mirror the kinds of operators used in
deep learning systems.

## Initial kernel scope

- GEMM with a naive baseline and a tiled shared-memory optimization.
- Layer norm with a baseline reduction strategy and an improved block-wise
  version.
- Softmax with a numerically stable reduction-oriented implementation and a
  tighter optimized variant.

The repository is intentionally small enough to reason about, profile, and
iterate on in public.

## Optimization themes

- Coalesced global memory access
- Shared-memory tiling
- Occupancy-aware launch configuration
- Reduction efficiency
- Synchronization minimization
- Global memory traffic reduction

## Repository plan

- `src/`: CUDA kernels, host launchers, and CLI entrypoints.
- `include/`: shared interfaces and utility headers.
- `benchmarks/`: microbenchmark drivers and experiment configs.
- `profiles/`: Nsight Compute command templates and collected notes.
- `docs/`: optimization narratives, methodology, and follow-up ideas.

The working roadmap lives in [docs/roadmap.md](docs/roadmap.md).

## Intended workflow

Build the benchmarks locally, verify correctness against CPU references, record
baseline timings, then profile selected kernels with Nsight Compute:

```powershell
cmake -S . -B build
cmake --build build --config Release
.\build\Release\dlkernellab_bench.exe --kernel gemm --variant baseline
```

Later commits will add per-kernel optimization notes and Nsight Compute command
recipes to reproduce the profiling passes.
