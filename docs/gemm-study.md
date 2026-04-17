# GEMM Study

## Kernel variants

This first kernel study compares two CUDA GEMM implementations:

- `baseline`: one thread computes one output element directly from global
  memory.
- `optimized`: a tiled shared-memory kernel that reuses input tiles before
  moving to the next `K` slice.

## What the baseline teaches

The naive kernel is intentionally simple so the profiler can show its pain
points clearly:

- repeated global loads for the same source values,
- limited data reuse,
- memory traffic dominating arithmetic work,
- performance sensitivity to the launch geometry.

## What changes in the tiled version

The tiled kernel is still straightforward, but it makes the main optimization
idea visible:

- load `A` and `B` sub-tiles cooperatively,
- reuse each tile for multiple multiply-accumulate operations,
- reduce redundant global memory transactions,
- keep synchronization local to the shared-memory staging loop.

## Expected Nsight Compute questions

When profiling the two variants, focus on:

- how global memory throughput changes,
- whether shared-memory tiling reduces stall pressure,
- whether achieved occupancy stays healthy with the chosen tile size,
- whether the optimized kernel improves effective FLOP throughput.

## Next optimization ideas

- test alternative tile sizes such as `32x8` or `32x16`,
- vectorize loads where alignment permits,
- explore register blocking to increase arithmetic intensity,
- compare wall-clock timing with event timing and profiler metrics.
