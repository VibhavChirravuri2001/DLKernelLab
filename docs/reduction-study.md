# Reduction Kernel Study

## Operators covered

This repository's reduction-focused slice now includes:

- layer norm without affine parameters,
- row-wise softmax with numerical stabilization.

Each operator has two implementations:

- `baseline`: one thread handles an entire row serially,
- `optimized`: one CUDA block cooperates on a row using shared-memory
  reductions.

## Why these baselines are useful

The serial-per-row baselines are intentionally inefficient, but they expose the
costs that matter in profiler traces:

- poor parallelism across elements inside a row,
- repeated traversal of the same data,
- weak occupancy when rows are wide,
- reduction work that is not shared effectively.

## What the optimized versions change

The optimized kernels move the reduction into block-cooperative stages:

- threads process strided chunks of the row,
- shared memory collects partial sums or maxima,
- the final normalization step is written back in parallel,
- synchronization is limited to the reduction boundaries.

## Profiler focus areas

For both layer norm and softmax, profile the baseline and optimized variants
with attention to:

- achieved occupancy,
- warp issue efficiency,
- memory throughput relative to row width,
- whether the optimized kernel reduces stall reasons tied to serialized work.

## Follow-up ideas

- add vectorized loads for wider rows,
- fuse more of the reduction/output path,
- compare one-block-per-row against multi-block row decomposition for long
  vectors,
- measure how row width changes the benefit of cooperative reductions.
