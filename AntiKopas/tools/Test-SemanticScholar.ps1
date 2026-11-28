# Windows PowerShell 5.1 or PowerShell 7+. No Django or model imports.
[CmdletBinding()]
param(
    [string]$DotEnvPath,
    [ValidateRange(2, 30)][int]$IntervalSeconds = 2,
    [ValidateRange(2, 3)][int]$SequentialRequests = 2,
    [switch]$SingleOnly
)

$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('DotEnvPath')) {
    $DotEnvPath = Join-Path (Split-Path -Parent $PSScriptRoot) '.env'
}
$key = [Environment]::GetEnvironmentVariable('SEMANTIC_SCHOLAR_API_KEY')
$keySource = 'process environment'
if ($null -eq $key -and (Test-Path -LiteralPath $DotEnvPath -PathType Leaf)) {
    $keySource = '.env'
    try {
        foreach ($line in (Get-Content -LiteralPath $DotEnvPath -Encoding UTF8)) {
            if ($line -notmatch '^\s*(?:export\s+)?SEMANTIC_SCHOLAR_API_KEY\s*=\s*(.*?)\s*$') { continue }
            $value = $Matches[1]
            if ($value -match '^"([^"]*)"\s*(?:#.*)?$' -or $value -match "^'([^']*)'\s*(?:#.*)?$") {
                $key = $Matches[1]
            } else {
                $key = ($value -replace '\s+#.*$', '').Trim()
            }
        }
    } catch {
        Write-Host 'Could not read the API key from .env.'
        exit 2
    }
}
if ([string]::IsNullOrWhiteSpace($key) -or $key -match '[\r\n]') {
    Write-Host 'No usable SEMANTIC_SCHOLAR_API_KEY found. Check .env or process environment.'
    exit 2
}

Add-Type -AssemblyName System.Net.Http
$handler = New-Object System.Net.Http.HttpClientHandler
$handler.AllowAutoRedirect = $false
$handler.UseCookies = $false
$client = [System.Net.Http.HttpClient]::new($handler)
$client.Timeout = [TimeSpan]::FromSeconds(15)
$uri = 'https://api.semanticscholar.org/graph/v1/paper/search?query=urban%20heat%20islands&limit=1&fields=paperId'
$count = if ($SingleOnly) { 1 } else { 1 + $SequentialRequests }

Write-Host "API key loaded from $keySource."
try {
    $client.DefaultRequestHeaders.Add('x-api-key', $key.Trim())
    for ($index = 0; $index -lt $count; $index++) {
        if ($index -gt 0) { Start-Sleep -Seconds $IntervalSeconds }
        $label = if ($index -eq 0) { 'single' } else { "sequence $index/$SequentialRequests" }
        $timer = [Diagnostics.Stopwatch]::StartNew()
        $response = $null
        try {
            $response = $client.GetAsync($uri).GetAwaiter().GetResult()
            $status = [int]$response.StatusCode
            Write-Host ("{0}: HTTP {1}, {2} ms" -f $label, $status, $timer.ElapsedMilliseconds)

            $retryAfter = $response.Headers.RetryAfter
            if ($null -ne $retryAfter) {
                Write-Host ("  Retry-After: {0}" -f $retryAfter.ToString())
            } else {
                Write-Host '  Retry-After: absent or invalid'
            }

            $rateHeaders = @($response.Headers | Where-Object { $_.Key -match '^(?:rate-?limit|x-rate-?limit)(?:-|$)' })
            foreach ($header in $rateHeaders) {
                # Limit printed values to telemetry-like values, not arbitrary response data.
                $value = $header.Value -join ', '
                if ($value.Length -le 200 -and $value -match '^[a-zA-Z0-9 .;,=:"/_+-]+$' -and
                    -not $value.Contains($key.Trim())) {
                    Write-Host ("  {0}: {1}" -f $header.Key, $value)
                } else {
                    Write-Host ("  {0}: present (value suppressed)" -f $header.Key)
                }
            }
            if ($rateHeaders.Count -eq 0) { Write-Host '  Rate-limit headers: none exposed' }

            if ($status -eq 429) {
                $waitSeconds = 30.0
                if ($null -ne $retryAfter) {
                    if ($null -ne $retryAfter.Delta) {
                        $waitSeconds = [Math]::Max($waitSeconds, $retryAfter.Delta.TotalSeconds)
                    } elseif ($null -ne $retryAfter.Date) {
                        $waitSeconds = [Math]::Max($waitSeconds, ($retryAfter.Date - [DateTimeOffset]::UtcNow).TotalSeconds)
                    }
                }
                Write-Host ("Stopped. No retry sent. Wait at least {0} seconds before any further request." -f [Math]::Ceiling($waitSeconds))
                exit 3
            }
            if ($status -ne 200) {
                Write-Host 'Stopped on non-200 response.'
                exit 4
            }
        } catch {
            Write-Host ("Stopped on connection or response error after {0} ms." -f $timer.ElapsedMilliseconds)
            exit 4
        } finally {
            if ($null -ne $response) { $response.Dispose() }
        }
    }
} catch {
    Write-Host 'Diagnostic could not initialize its request.'
    exit 2
} finally {
    $client.Dispose()
}
