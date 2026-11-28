# Windows PowerShell 5.1. Reuses work\training-venv and the research acquisition tools.
[CmdletBinding()]
param(
    [ValidateSet('ReviewSources','Download','Extract','Plan','Generate','Validate','Train','Evaluate')]
    [string]$Stage,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Run = 'pilot',
    [string]$Pending = '.\work\pending-20261128-124552-527.csv',
    [string]$Review,
    [string]$Sources,
    [string]$BatchIn,
    [string]$BatchOut,
    [string]$Base,
    [string]$BaseApproval,
    [string]$Report,
    [ValidateSet('cpu','cuda')][string]$Device = 'cpu',
    [ValidateRange(0,60)][int]$Budget = 30,
    [switch]$Resume,
    [switch]$DryRun,
    [switch]$RunTraining
)
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'work'
$folder = Join-Path $work $Run
$python = Join-Path $work 'training-venv\Scripts\python.exe'
$research = Join-Path $PSScriptRoot 'AcademicV4.ps1'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
if (-not $Review) { $Review = Join-Path $folder 'review.csv' }
if (-not $Sources) { $Sources = Join-Path $folder 'sources.csv' }
if (-not $Report) { $Report = Join-Path $folder "mvp-eval-$Device-$stamp.json" }
$extracted = Join-Path $folder 'extracted'
$runModel = Join-Path $folder 'train-mvp-minilm'
if (-not $Stage) { throw 'Specify -Stage. See WINDOWS_V4_MVP.md.' }
if ($DryRun -and $Stage -in @('Plan','Generate','Validate')) { throw '-DryRun does not apply to this stage.' }
if (-not (Test-Path -LiteralPath $python)) { throw 'Existing training Python was not found.' }

function Run-Local([string]$Script, [string[]]$Arguments) {
    & $python (Join-Path $PSScriptRoot $Script) @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Script failed with exit code $LASTEXITCODE." }
}

switch ($Stage) {
    'ReviewSources' {
        $out = Join-Path $folder "review-hints-$stamp.csv"
        $options = @('--pending', $Pending, '--out', $out, '--cache',
            (Join-Path $work 'mvp-publisher-hints.json'), '--budget', $Budget)
        if (Test-Path -LiteralPath $Review) { $options += @('--review', $Review) }
        if ($DryRun) { $options += '--dry-run' }
        Run-Local 'mvp_sources.py' $options
        if (-not $DryRun) { Write-Output $out }
    }
    'Download' {
        if ($Review -ne (Join-Path $folder 'review.csv')) { throw 'Use review.csv in the run for Download.' }
        & $research -Stage DownloadVerified -Run $Run -Pending $Pending -Sources $Sources -Resume:$Resume -DryRun:$DryRun
    }
    'Extract' { & $research -Stage Extract -Run $Run -Sources $Sources -Resume:$Resume -DryRun:$DryRun }
    'Plan' {
        Run-Local 'mvp_data.py' @('plan','--sources',$Sources,'--review',$Review,'--out',(Join-Path $folder 'source-plan.csv'))
    }
    'Generate' {
        if ($Sources -ne (Join-Path $folder 'sources.csv')) { throw 'Place the verified manifest at sources.csv in the MVP run.' }
        $options = @('generate','--folder',$folder,'--extracted',$extracted)
        if ($BatchIn) { $options += @('--batch-in',$BatchIn) }
        if ($BatchOut) { $options += @('--batch-out',$BatchOut) }
        Run-Local 'mvp_data.py' $options
    }
    'Validate' { Run-Local 'mvp_data.py' @('seal','--folder',$folder) }
    'Train' {
        if (-not ($DryRun -or $RunTraining)) { throw 'Training requires -RunTraining or -DryRun.' }
        if (-not $Base -or -not $BaseApproval) { throw 'Provide reviewed -Base and -BaseApproval.' }
        $options = @('--mvp','--dataset',$folder,'--base',$Base,'--base-approval',$BaseApproval,
                     '--mode','minilm','--out',$runModel)
        if ($Resume) { $options += '--resume' }
        if ($DryRun) { $options += '--dry-run' } else { $options += '--run' }
        Run-Local 'experiment_model.py' $options
    }
    'Evaluate' {
        $options = @('evaluate','--mvp','--dataset',$folder,'--v1',
            (Join-Path $PSScriptRoot '..\..\models\antikopas-cross-encoder'),
            '--candidate',(Join-Path $runModel 'model'),'--device',$Device,'--out',$Report)
        if ($DryRun) { $options += '--dry-run' }
        Run-Local 'experiment_eval.py' $options
    }
}
