<#
.SYNOPSIS
  Configures and builds ABPNN with CMake, and optionally runs the tests.

.DESCRIPTION
  LibTorch is located from -TorchDir, then $env:ABPNN_TORCH_DIR, then the installed Python
  torch package (torch.utils.cmake_prefix_path). Executables are written to build\bin.

.EXAMPLE
  .\scripts\build.ps1 -Test
#>
param(
  [ValidateSet('Release', 'RelWithDebInfo', 'Debug')]
  [string]$Config = 'Release',
  [string]$TorchDir = '',
  [string]$BuildDir = '',
  [switch]$Test
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) { $BuildDir = Join-Path $root 'build' }
if (-not $TorchDir) { $TorchDir = $env:ABPNN_TORCH_DIR }
if (-not $TorchDir) {
  $TorchDir = (& python -c "import torch; print(torch.utils.cmake_prefix_path)" 2>$null)
  if ($LASTEXITCODE -ne 0 -or -not $TorchDir) {
    throw 'LibTorch not found. Install the torch Python package, or pass -TorchDir <path to libtorch>.'
  }
}
Write-Host "LibTorch: $TorchDir"

cmake -S $root -B $BuildDir "-DCMAKE_PREFIX_PATH=$TorchDir"
if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed.' }
cmake --build $BuildDir --config $Config --parallel
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }

if ($Test) {
  ctest --test-dir $BuildDir -C $Config --output-on-failure
  if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
}
Write-Host "Executables: $(Join-Path $BuildDir 'bin')"
