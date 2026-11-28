# Windows PowerShell 5.1. This setup owns only work\training-venv.
[CmdletBinding()]
param([switch]$PlanOnly)

$ErrorActionPreference = 'Stop'
$environment = Join-Path $PSScriptRoot 'work\training-venv'
$python = Join-Path $environment 'Scripts\python.exe'
$requirements = Join-Path $PSScriptRoot 'requirements-training.txt'
$torchVersion = '2.8.0+cu126'
$torchIndex = 'https://download.pytorch.org/whl/cu126'

if ($PlanOnly) {
    Write-Output "Python: Windows x64 3.12"
    Write-Output "Environment: $environment"
    Write-Output "Torch: $torchVersion from $torchIndex"
    Write-Output "Additional packages: $requirements"
    return
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE."
    }
}

# Reparse points can lead to the application's environment or another location.
foreach ($path in @((Join-Path $PSScriptRoot 'work'), $environment)) {
    if (Test-Path -LiteralPath $path) {
        if ((Get-Item -LiteralPath $path).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "The training path cannot be a symlink or junction."
        }
    }
}

$checkPython = "import struct,sys; assert sys.platform=='win32' and sys.version_info[:2]==(3,12) and struct.calcsize('P')==8"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    if (Test-Path -LiteralPath $environment) {
        throw 'Training environment exists but is incomplete. Inspect it before rebuilding it.'
    }
    Invoke-Checked 'py.exe' @('-3.12', '-c', $checkPython)
    Invoke-Checked 'py.exe' @('-3.12', '-m', 'venv', $environment)
}
$checkVenv = "from pathlib import Path; import sys; assert Path(sys.prefix).resolve()==Path(sys.argv[1]).resolve()"
Invoke-Checked $python @('-I', '-c', $checkPython)
Invoke-Checked $python @('-I', '-c', $checkVenv, $environment)
Invoke-Checked $python @('-m', 'pip', '--isolated', 'install', '--index-url', $torchIndex, "torch==$torchVersion")
Invoke-Checked $python @('-m', 'pip', '--isolated', 'install', '--index-url', 'https://pypi.org/simple', '-r', $requirements)
Invoke-Checked $python @('-m', 'pip', 'check')
Invoke-Checked $python @('-c', "import torch; assert torch.__version__ == '2.8.0+cu126' and torch.version.cuda == '12.6'")
Write-Output 'Training environment prepared. Run Test-GPU.ps1 to verify CUDA.'
