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

## Current status

The lab currently includes runnable implementations for:

- GEMM baseline and tiled shared-memory variants
- Layer norm baseline and block-reduction variants
- Softmax baseline and block-reduction variants

Each implemented kernel path is paired with:

- a CPU reference for correctness checks,
- a benchmark entrypoint that can compare baseline vs optimized variants,
- focused notes about what to inspect in Nsight Compute.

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

## Benchmark examples

```powershell
.\build\Release\dlkernellab_bench.exe --kernel gemm --variant all --rows 1024 --cols 1024 --inner 1024
.\build\Release\dlkernellab_bench.exe --kernel layer_norm --variant all --rows 4096 --cols 1024
.\build\Release\dlkernellab_bench.exe --kernel softmax --variant all --rows 4096 --cols 1024
```

More benchmark and profiler examples are documented in:

- [benchmarks/README.md](benchmarks/README.md)
- [docs/profiling-workflow.md](docs/profiling-workflow.md)
- [profiles/README.md](profiles/README.md)
