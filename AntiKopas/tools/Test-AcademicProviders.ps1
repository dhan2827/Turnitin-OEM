# Windows PowerShell 5.1 and PowerShell 7. Uses the backend Python environment.
[CmdletBinding()]
param(
    [ValidateSet('OpenAlex', 'OpenAIRE', 'DOAJ', 'Crossref', 'CORE', 'All')]
    [string]$Provider = 'OpenAlex',
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'benchmark_academic_providers.py'
& $Python $script --provider $Provider.ToLowerInvariant()
exit $LASTEXITCODE
