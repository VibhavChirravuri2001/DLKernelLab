param(
    [ValidateSet("gemm", "layer_norm", "softmax")]
    [string]$Kernel = "gemm",

    [ValidateSet("baseline", "optimized")]
    [string]$Variant = "baseline",

    [string]$ExePath = ".\\build\\Release\\dlkernellab_bench.exe",
    [string]$OutputDir = "profiles\\output",
    [int]$Rows = 1024,
    [int]$Cols = 1024,
    [int]$Inner = 1024,
    [int]$Warmup = 5,
    [int]$Iters = 25,
    [float]$Epsilon = 1.0e-5
)

New-Item -ItemType Directory -Force $OutputDir | Out-Null

$reportName = if ($Kernel -eq "gemm") {
    "$Kernel-$Variant-r$Rows-c$Cols-k$Inner"
} else {
    "$Kernel-$Variant-r$Rows-c$Cols"
}

$reportPath = Join-Path $OutputDir $reportName

$ncuArgs = @(
    "--set", "full",
    "--target-processes", "all",
    "--export", $reportPath,
    $ExePath,
    "--kernel", $Kernel,
    "--variant", $Variant,
    "--rows", $Rows,
    "--cols", $Cols,
    "--inner", $Inner,
    "--warmup", $Warmup,
    "--iters", $Iters,
    "--epsilon", $Epsilon
)

Write-Host "Running:" -NoNewline
Write-Host " ncu $($ncuArgs -join ' ')"

& ncu @ncuArgs

if ($LASTEXITCODE -ne 0) {
    throw "ncu exited with code $LASTEXITCODE"
}
