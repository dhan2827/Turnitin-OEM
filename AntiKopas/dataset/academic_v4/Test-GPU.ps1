# Windows PowerShell 5.1.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot 'work\training-venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Run Setup-Training.ps1 first.'
}
$nvidia = Get-Command nvidia-smi.exe -ErrorAction Stop
& $nvidia.Source '--query-gpu=name,driver_version,memory.total' '--format=csv'
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi did not report the GPU and driver.' }

& $python (Join-Path $PSScriptRoot 'gpu_smoke.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
