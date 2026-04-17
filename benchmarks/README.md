# Benchmark Guide

## CLI shape

The benchmark executable accepts the same high-level arguments for all kernels:

- `--kernel <gemm|layer_norm|softmax>`
- `--variant <baseline|optimized|all>`
- `--warmup <count>`
- `--iters <count>`
- `--rows <value>`
- `--cols <value>`
- `--inner <value>` for GEMM
- `--epsilon <value>` for layer norm
- `--no-verify` to skip CPU reference checking

## Example runs

### GEMM

```powershell
.\build\Release\dlkernellab_bench.exe --kernel gemm --variant baseline --rows 1024 --cols 1024 --inner 1024
.\build\Release\dlkernellab_bench.exe --kernel gemm --variant optimized --rows 2048 --cols 2048 --inner 2048
```

### Layer norm

```powershell
.\build\Release\dlkernellab_bench.exe --kernel layer_norm --variant all --rows 4096 --cols 768
.\build\Release\dlkernellab_bench.exe --kernel layer_norm --variant optimized --rows 8192 --cols 1024 --epsilon 1e-5
```

### Softmax

```powershell
.\build\Release\dlkernellab_bench.exe --kernel softmax --variant all --rows 4096 --cols 1024
.\build\Release\dlkernellab_bench.exe --kernel softmax --variant optimized --rows 8192 --cols 2048
```

## Suggested experiment matrix

- Sweep row widths such as `256`, `512`, `1024`, and `2048`.
- Keep warmup small but stable, such as `5`.
- Use at least `25` measured iterations for quick comparisons.
- Record both timing output and the matching Nsight Compute report name.
