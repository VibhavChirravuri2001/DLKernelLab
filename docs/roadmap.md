# Roadmap

## Phase 1: Repository bootstrap

- Set up a CMake-based CUDA project with benchmark-friendly targets.
- Add a small utility layer for error handling, timing, and tensor generation.
- Define a consistent benchmark CLI shape so each kernel can be exercised the
  same way.

## Phase 2: GEMM kernel study

- Implement a naive baseline GEMM kernel.
- Add a tiled shared-memory GEMM kernel.
- Benchmark both across representative matrix sizes.
- Capture optimization notes around coalescing, tile size, occupancy, and
  synchronization costs.

## Phase 3: Reduction-oriented kernels

- Implement a baseline layer norm kernel.
- Implement an optimized layer norm kernel with tighter reduction structure.
- Implement baseline and optimized softmax kernels.
- Compare the reduction strategies and document the tradeoffs.

## Phase 4: Profiling workflow

- Add Nsight Compute command recipes for each kernel/variant.
- Create profile note templates for before/after comparisons.
- Summarize bottlenecks using metrics that matter for the kernel shape.

## Phase 5: Evidence packaging

- Write a concise methodology doc describing benchmark conditions.
- Add kernel-specific writeups with expected bottlenecks and optimization steps.
- Keep the repo runnable enough that another engineer can reproduce the flow.

## Commit strategy

The repo should grow in small, reviewable slices:

- docs and scope definition,
- build and benchmark scaffolding,
- GEMM baseline and optimization,
- reduction kernels,
- profiling and optimization documentation.
