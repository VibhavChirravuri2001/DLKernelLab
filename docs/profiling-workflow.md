# Profiling Workflow

## Goal

Use Nsight Compute to compare each baseline kernel against its optimized
counterpart, then turn the observed bottlenecks into short engineering notes.

## Recommended loop

1. Build the benchmark target in release mode on a CUDA-capable machine.
2. Run one correctness-checked benchmark for the kernel and shape of interest.
3. Capture a baseline Nsight Compute report.
4. Capture an optimized Nsight Compute report with the same shape.
5. Summarize what changed in memory behavior, reduction efficiency, and overall
   throughput.

## What to write down

For each kernel study, record:

- test shape and launch variant,
- average runtime from the benchmark executable,
- the dominant bottleneck you observed,
- which optimization changed the picture,
- what still looks limiting after the optimization.

## Kernel-specific prompts

### GEMM

- Is the baseline dominated by redundant global loads?
- Does shared-memory tiling improve effective FLOP throughput?
- Does the selected tile size appear to keep occupancy in a healthy range?

### Layer norm

- How much serialized work exists in the baseline row-wise implementation?
- Does the block reduction improve utilization on wider rows?
- Is the normalized writeback path still memory-bound after the reduction step?

### Softmax

- How costly is the row-wise max and sum pass in the baseline?
- Does the cooperative reduction reduce visible stall pressure?
- How does row width change the benefit of the optimized kernel?

## Output organization

- Store exported Nsight Compute reports under `profiles/output/`.
- Keep short interpretation notes beside the run in the relevant docs file.
- Prefer before/after pairs with the same problem size and iteration count.
