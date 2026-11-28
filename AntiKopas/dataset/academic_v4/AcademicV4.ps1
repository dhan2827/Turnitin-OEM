# Windows PowerShell 5.1. Operates only on local pilot artifacts.
[CmdletBinding()]
param(
    [ValidateSet('Status','VerifySources','DownloadVerified','Extract','PreparePairs','PrepareAnnotation',
                 'Agreement','Finalize','Groups','ValidateDataset','Train','Evaluate','CheckCandidate')]
    [string]$Stage = 'Status',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Run = 'pilot',
    [string]$Pending,
    [string]$Sources,
    [string]$Pairs,
    [string]$Release,
    [string]$ApprovedPilot,
    [string]$Base,
    [string]$BaseApproval,
    [string]$IndoBertBase,
    [string[]]$Candidate,
    [string]$Report,
    [ValidateSet('minilm','indobert-lora')][string]$Model = 'minilm',
    [ValidateSet('cpu','cuda')][string]$Device = 'cpu',
    [ValidateSet(128,256)][int]$Length = 128,
    [ValidateSet(1,2)][int]$Microbatch = 1,
    [ValidateRange(1,32)][int]$Accumulation = 8,
    [ValidateRange(1,5)][int]$MaxDownloads = 5,
    [switch]$WithV1,
    [switch]$Fp32,
    [switch]$Resume,
    [switch]$Draft,
    [switch]$DryRun,
    [switch]$RunTraining
)

$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'work'
$folder = Join-Path $work $Run
$python = Join-Path $work 'training-venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
if (-not $Sources) { $Sources = Join-Path $folder 'sources.csv' }
if (-not $Pairs) { $Pairs = Join-Path $folder 'pairs.csv' }
$reviews = Join-Path $folder 'review.csv'
$artifacts = Join-Path $folder 'artifacts'
$extracted = Join-Path $folder 'extracted'
$blind = Join-Path $folder 'blind.csv'
$annotatorA = Join-Path $folder 'annotator_a.csv'
$annotatorB = Join-Path $folder 'annotator_b.csv'
$decisions = Join-Path $folder 'adjudication.csv'
if (-not $Report) { $Report = Join-Path $folder "evaluation-$Device-$stamp.json" }

function Require-Path([string]$PathToCheck, [string]$Label) {
    if (-not $PathToCheck -or -not (Test-Path -LiteralPath $PathToCheck)) {
        throw "Missing prerequisite: $Label"
    }
}

function Invoke-Local([string]$Script, [string[]]$Arguments) {
    if ($DryRun -and $Stage -notin @('VerifySources','DownloadVerified','ValidateDataset','Train','Evaluate','CheckCandidate')) {
        Write-Output ('Dry run: ' + $Script)
        Write-Output ($Arguments -join ' ')
        return
    }
    & $python (Join-Path $PSScriptRoot $Script) @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Script failed with exit code $LASTEXITCODE." }
}

if ($Stage -eq 'Status') {
    [ordered]@{
        workspace = $folder
        training_python = (Test-Path -LiteralPath $python)
        pending_input = [bool]($Pending -and (Test-Path -LiteralPath $Pending))
        review = (Test-Path -LiteralPath $reviews)
        sources = (Test-Path -LiteralPath $Sources)
        extraction = (Test-Path -LiteralPath (Join-Path $extracted 'extraction.csv'))
        pairs = (Test-Path -LiteralPath $Pairs)
        annotation_a = (Test-Path -LiteralPath $annotatorA)
        annotation_b = (Test-Path -LiteralPath $annotatorB)
        sealed_release = [bool]($Release -and (Test-Path -LiteralPath (Join-Path $Release 'release.json')))
    } | ConvertTo-Json
    exit 0
}

if ($Stage -eq 'Train' -and -not ($DryRun -or $RunTraining)) {
    throw 'Training requires -RunTraining. Use -DryRun to validate prerequisites.'
}
Require-Path $python 'training Python 3.12'
if (-not $DryRun) { New-Item -ItemType Directory -Path $folder -Force | Out-Null }
$pilotArgs = @('--sources', $Sources, '--pairs', $Pairs)
if ($Draft) { $pilotArgs += '--draft' }
$reviewArgs = @('--pending', $Pending)
$readOnly = @()
if ($DryRun) { $readOnly += '--dry-run' }

try {
    switch ($Stage) {
        'VerifySources' {
            Require-Path $Pending 'existing pending CSV'
            $out = $reviews
            if ($Resume -and (Test-Path -LiteralPath $reviews)) {
                $reviewArgs += @('--reviews', $reviews)
                $out = Join-Path $folder "review-check-$stamp.csv"
            }
            Invoke-Local 'review_sources.py' (@('verify') + $reviewArgs + @('--out', $out) + $readOnly)
        }
        'DownloadVerified' {
            Require-Path $Pending 'existing pending CSV'
            Require-Path $reviews 'human-reviewed source CSV'
            $out = $Sources
            if ($Resume -and (Test-Path -LiteralPath $Sources)) {
                $out = Join-Path $folder "sources-$stamp.csv"
                Write-Output "Resumed manifest: $out"
            }
            Invoke-Local 'review_sources.py' (@('download') + $reviewArgs + @('--reviews', $reviews, '--out', $out,
                '--artifacts', $artifacts, '--failures', (Join-Path $folder "download-errors-$stamp.csv"),
                '--max-requests', $MaxDownloads) + $readOnly)
        }
        'Extract' {
            Require-Path $Sources 'verified source manifest'
            Require-Path $artifacts 'local article directory'
            $params = @('extract', '--sources', $Sources, '--artifacts', $artifacts, '--out', $extracted)
            if ($Resume) { $params += '--resume' }
            Invoke-Local 'prepare_pairs.py' $params
        }
        'PreparePairs' {
            $proposals = Join-Path $folder 'proposals.csv'
            Require-Path $Sources 'verified source manifest'
            Require-Path (Join-Path $extracted 'extraction.csv') 'extraction manifest'
            Require-Path $proposals 'curated proposals CSV'
            $params = @('prepare', '--sources', $Sources, '--proposals', $proposals, '--out', $Pairs,
                '--extracted', $extracted, '--provenance', (Join-Path $folder 'proposal-provenance.csv'))
            if ($ApprovedPilot) { $params += @('--pilot-release', $ApprovedPilot) }
            Invoke-Local 'prepare_pairs.py' $params
        }
        'PrepareAnnotation' {
            Require-Path $Sources 'verified source manifest'
            Require-Path $Pairs 'candidate pairs CSV'
            $params = @('blind') + $pilotArgs + @('--out', $blind)
            if ($Resume) { $params += '--resume' }
            Invoke-Local 'pilot.py' $params
            if (-not $DryRun) {
                foreach ($target in @($annotatorA, $annotatorB)) {
                    if (-not (Test-Path -LiteralPath $target)) {
                        [IO.File]::Copy($blind, $target, $false)
                    }
                }
                Invoke-Local 'pilot.py' (@('agreement') + $pilotArgs + @('--a', $annotatorA, '--b', $annotatorB))
            }
        }
        'Agreement' {
            Invoke-Local 'pilot.py' (@('agreement') + $pilotArgs + @('--a', $annotatorA, '--b', $annotatorB,
                '--queue', $decisions))
        }
        'Finalize' {
            Invoke-Local 'pilot.py' (@('finalize') + $pilotArgs + @('--a', $annotatorA, '--b', $annotatorB,
                '--adjudication', $decisions, '--out', (Join-Path $folder 'final_labels.csv')))
        }
        'Groups' {
            Invoke-Local 'pilot.py' (@('groups') + $pilotArgs + @('--out', (Join-Path $folder 'splits.csv')))
        }
        'ValidateDataset' {
            if ($Release) {
                Invoke-Local 'experiment_data.py' (@('--folder', $Release) + $readOnly)
            } else {
                $splits = Join-Path $folder 'splits.csv'
                if (Test-Path -LiteralPath $splits) { $pilotArgs += @('--splits', $splits) }
                Invoke-Local 'pilot.py' (@('validate') + $pilotArgs)
            }
        }
        'Train' {
            Require-Path $Release 'sealed expanded release directory'
            Require-Path $Base 'reviewed local base checkpoint'
            Require-Path $BaseApproval 'base provenance approval JSON'
            $params = @('--dataset', $Release, '--base', $Base, '--base-approval', $BaseApproval,
                '--mode', $Model, '--out', (Join-Path $folder "train-$Model"), '--length', $Length,
                '--microbatch', $Microbatch, '--accumulation', $Accumulation)
            if ($Resume) { $params += '--resume' }
            if ($Fp32) { $params += '--fp32' }
            if ($DryRun) { $params += '--dry-run' } else { $params += '--run' }
            Invoke-Local 'experiment_model.py' $params
        }
        'Evaluate' {
            Require-Path $Release 'sealed expanded release directory'
            $params = @('evaluate', '--dataset', $Release, '--device', $Device, '--out', $Report)
            foreach ($path in $Candidate) { $params += @('--candidate', $path) }
            if ($WithV1) { $params += @('--v1', (Join-Path $PSScriptRoot '..\..\models\antikopas-cross-encoder')) }
            if ($IndoBertBase) { $params += @('--indobert-base', $IndoBertBase) }
            Invoke-Local 'experiment_eval.py' ($params + $readOnly)
        }
        'CheckCandidate' {
            if ($Candidate.Count -ne 1) { throw 'Provide one candidate directory for compatibility checks.' }
            $params = @('check', '--dataset', $Release, '--candidate', $Candidate[0], '--report', $Report)
            if ($IndoBertBase) { $params += @('--indobert-base', $IndoBertBase) }
            Invoke-Local 'experiment_eval.py' $params
        }
    }
} catch {
    if (-not $DryRun) {
        @{timestamp=(Get-Date -Format o); stage=$Stage; result='failed'} | ConvertTo-Json -Compress |
            Add-Content -LiteralPath (Join-Path $folder 'stage-errors.jsonl') -Encoding UTF8
    }
    throw
}
