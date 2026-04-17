# Nsight Compute Recipes

## Quick start

You can profile any implemented kernel directly with `ncu` or by using the
helper script in `scripts/profile_kernel.ps1`.

### Direct command pattern

```powershell
ncu --set full --target-processes all --export profiles/output/gemm-baseline `
  .\build\Release\dlkernellab_bench.exe --kernel gemm --variant baseline --rows 1024 --cols 1024 --inner 1024
```

### Helper script pattern

```powershell
.\scripts\profile_kernel.ps1 -Kernel gemm -Variant optimized -Rows 1024 -Cols 1024 -Inner 1024
```

## Suggested report naming

Use report names that make before/after comparisons obvious:

- `gemm-baseline-r1024-c1024-k1024`
- `gemm-optimized-r1024-c1024-k1024`
- `layer_norm-baseline-r4096-c1024`
- `softmax-optimized-r4096-c1024`

## Interpretation hints

- Compare the same shape and iteration settings across variants.
- Treat the benchmark runtime and profiler report as a pair.
- Write down one bottleneck and one improvement, not a giant dump of metrics.
