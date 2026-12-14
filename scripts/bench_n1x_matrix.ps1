#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$OutputDirectory,
    [int]$Port = 9123,
    [int[]]$Contexts = @(4096,16384,32768,65536),
    [int[]]$Clients = @(2,4,8),
    [switch]$SummaryOnly
)
$ErrorActionPreference = 'Stop'
$csv = Join-Path $OutputDirectory 'matrix.csv'
$csv = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($csv)
$summary = [ordered]@{}
if (Test-Path -LiteralPath $csv) {
    foreach ($cell in Import-Csv -LiteralPath $csv) {
        $summary["$($cell.clients)-$($cell.context)"] = $cell
    }
}
foreach ($length in $Contexts) {
    foreach ($count in $Clients) {
        $base = Join-Path $OutputDirectory "c$count-$length"
        $dir = $base
        $attempt = 1
        while (!(Test-Path -LiteralPath "$dir/metrics.txt") -and (Test-Path -LiteralPath "$dir/runs.jsonl")) {
            $attempt++
            $dir = "$base-attempt$attempt"
        }
        if (!(Test-Path -LiteralPath "$dir/metrics.txt")) {
            if ($SummaryOnly) { Write-Host "No completed run for $count clients at $length positions"; continue }
            Write-Host "Testing $count clients at $length positions"
            & "$PSScriptRoot/bench_n1x.ps1" -Suite ContextLimit -Clients $count -ContextTokens $length -Port $Port -OutputDirectory $dir
        }
        $group = Get-Content -Raw "$dir/group.json" | ConvertFrom-Json
        $rows = @(Get-Content "$dir/runs.jsonl" | ConvertFrom-Json | Where-Object label -Like 'limit_*')
        if ($group.clients -ne $count -or $group.context -ne $length -or $group.wall_ms -le 0 -or
            $rows.Count -ne $count -or !$group.all_keys_recalled) { throw "Invalid results in $dir" }
        for ($j=0; $j -lt $count; $j++) {
            $row = $rows[$j]
            if ($row.label -ne "limit_$j" -or $row.prompt -ne ($length-160) -or $row.cached -ne 0 -or $row.tokens -ne 128) {
                throw "Unexpected lane data for $dir, lane $j"
            }
        }
        $gaps = foreach ($row in $rows) {
            for ($i=1; $i -lt $row.event_ms.Count; $i++) {
                $row.event_ms[$i] - $row.event_ms[$i-1]
            }
        }
        $summary["$count-$length"] = [pscustomobject]@{
            clients=$count
            context=$length
            max_ttft_ms=($rows.first_ms | Measure-Object -Maximum).Maximum
            max_event_gap_ms=($gaps | Measure-Object -Maximum).Maximum
            slowest_decode_tps=($rows.decode_tps | Measure-Object -Minimum).Minimum
            aggregate_e2e_tps=1000*($rows.tokens | Measure-Object -Sum).Sum/$group.wall_ms
        }
        $summary.Values | Export-Csv -LiteralPath "$csv.tmp"
        [IO.File]::Move("$csv.tmp", $csv, $true)
    }
}
