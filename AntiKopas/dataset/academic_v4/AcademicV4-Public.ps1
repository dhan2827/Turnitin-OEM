# Windows PowerShell 5.1. Uses existing work\training-venv.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Inspect','Prepare','Validate','Train','Evaluate')]
    [string]$Stage,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Run = 'public-minilm',
    [ValidateRange(3000,5000)][int]$Target = 4000,
    [string]$InputRoot,
    [string]$Base,
    [string]$BaseApproval,
    [string]$Report,
    [ValidateSet('cpu','cuda')][string]$Device = 'cpu',
    [switch]$DryRun,
    [switch]$Resume,
    [switch]$RunTraining
)
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'work'
$python = Join-Path $work 'training-venv\Scripts\python.exe'
$folder = Join-Path $work $Run
$training = Join-Path $folder 'trained-minilm'
if (-not $InputRoot) { $InputRoot = Join-Path $work 'public-datasets' }
if (-not $Base) { $Base = Join-Path $PSScriptRoot '..\..\models\antikopas-cross-encoder' }
if (-not $BaseApproval) { $BaseApproval = Join-Path $folder 'base-approval.json' }
if (-not $Report) { $Report = Join-Path $folder "evaluation-$Device.json" }
if ($Stage -eq 'Train' -and -not ($DryRun -or $RunTraining)) {
    throw 'Training requires -RunTraining. Use -DryRun first.'
}
if ($Resume -and $Stage -eq 'Evaluate') {
    throw 'Do not resume holdout evaluation. Retain the report or choose a new -Report for another device.'
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Existing training Python was not found.'
}

function Run-Local([string]$Script, [string[]]$Options) {
    & $python (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "$Script failed with exit code $LASTEXITCODE." }
}
$preview = @()
if ($DryRun) { $preview += '--dry-run' }
switch ($Stage) {
    { $_ -in 'Inspect','Prepare' } {
        Run-Local 'public_data.py' (@($Stage.ToLowerInvariant(),'--folder',$folder,'--input',$InputRoot,
            '--target',$Target) + $preview)
    }
    'Validate' {
        Run-Local 'public_data.py' (@('validate','--folder',$folder) + $preview)
    }
    'Train' {
        $options = @('--public','--dataset',$folder,'--base',$Base,'--base-approval',$BaseApproval,
            '--mode','minilm','--out',$training,'--length','128','--microbatch','1',
            '--accumulation','8','--learning-rate','0.00002','--epochs','3','--seed','42')
        if ($Resume) { $options += '--resume' }
        if ($DryRun) { $options += '--dry-run' } else { $options += '--run' }
        Run-Local 'experiment_model.py' $options
    }
    'Evaluate' {
        $v1 = Join-Path $PSScriptRoot '..\..\models\antikopas-cross-encoder'
        $options = @('evaluate','--public','--dataset',$folder,'--v1',$v1,
            '--candidate',(Join-Path $training 'model'),'--device',$Device,'--out',$Report)
        Run-Local 'experiment_eval.py' ($options + $preview)
    }
}
