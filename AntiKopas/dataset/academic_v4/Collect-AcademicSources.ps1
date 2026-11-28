# Metadata only. Uses Python 3.12 and does not depend on the training venv.
[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Resume,
    [ValidateSet('openalex','doaj','crossref')][string[]]$Provider,
    [ValidateSet('pendidikan','teknologi_informasi','kesehatan','ekonomi','lingkungan','sosial')][string[]]$Topic,
    [ValidateRange(1,18)][int]$MaxRequests = 18
)

$ErrorActionPreference = 'Stop'
$stamp = (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
$arguments = @('-3.12', (Join-Path $PSScriptRoot 'collect_sources.py'),
    '--cache', (Join-Path $PSScriptRoot 'work\discovery-cache.json'),
    '--out', (Join-Path $PSScriptRoot "work\pending-$stamp.csv"),
    '--failures', (Join-Path $PSScriptRoot "work\failures-$stamp.csv"),
    '--max-requests', $MaxRequests)
if ($DryRun) { $arguments += '--dry-run' }
if ($Resume) { $arguments += '--resume' }
foreach ($value in $Provider) { $arguments += @('--provider', $value.ToLowerInvariant()) }
foreach ($value in $Topic) { $arguments += @('--topic', $value.ToLowerInvariant()) }
& py.exe @arguments
exit $LASTEXITCODE
