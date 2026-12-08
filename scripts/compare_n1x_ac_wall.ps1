[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$PlainDirectory,
    [Parameter(Mandatory)][string]$MtpDirectory
)
$ErrorActionPreference='Stop'
if ((Resolve-Path -LiteralPath $PlainDirectory).Path -eq (Resolve-Path -LiteralPath $MtpDirectory).Path) {
    throw 'Supply separate plain and DotH AC run directories'
}
$baseline=Import-Csv (Join-Path $PSScriptRoot '../docs/N1X_QWEN38_RUNS.csv')
foreach ($run in 'plain-ac','mtp-ac') {
    $dir=if ($run -eq 'plain-ac') { $PlainDirectory } else { $MtpDirectory }
    $window=Get-Content -Raw -LiteralPath (Join-Path $dir 'power-window.json') | ConvertFrom-Json
    if ($window.expected_power -ne 'AC' -or $window.generated_tokens -ne 3200) {
        throw "Expected five completed AC rounds in $dir"
    }
    $rows=@(Get-Content -LiteralPath (Join-Path $dir 'runs.jsonl') | ForEach-Object { $_ | ConvertFrom-Json })
    foreach ($rep in 1..5) {
        foreach ($lane in 'fixed_2048','fixed_c4_0','fixed_c4_1','fixed_c4_2','fixed_c4_3') {
            $r=@($rows | Where-Object { $_.label -eq $lane -and $_.rep -eq $rep })
            if ($r.Count -ne 1 -or $r[0].prompt -ne 2048 -or $r[0].tokens -ne 128 -or
                $null -eq $r[0].cached -or $r[0].cached -ne 0) { throw "Unexpected $run round $rep $lane usage" }
        }
        $batch=@($rows | Where-Object { $_.label -eq 'fixed_c4' -and $_.rep -eq $rep })
        if ($batch.Count -ne 1 -or $batch[0].tokens -ne 512) { throw "Incomplete $run C4 round $rep" }
    }
    foreach ($cell in 'fixed_2048','fixed_c4') {
        $old=@($baseline | Where-Object { $_.run -eq $run -and $_.cell -eq $cell } |
            ForEach-Object { [double]::Parse($_.total_ms,[CultureInfo]::InvariantCulture) / 1000 } | Sort-Object)
        $new=@($rows | Where-Object label -eq $cell | ForEach-Object { [double]$_.end_ms / 1000 } | Sort-Object)
        if ($old.Count -ne 5 -or $new.Count -ne 5 -or $old[0] -le 0 -or $new[0] -le 0) { throw "Invalid $run $cell wall times" }
        [pscustomobject]@{
            mode=$run
            clients=if ($cell -eq 'fixed_2048') { 1 } else { 4 }
            baseline_median_s=[Math]::Round($old[2],3)
            candidate_median_s=[Math]::Round($new[2],3)
            wall_change_pct=[Math]::Round(100*($new[2]/$old[2]-1),2)
            baseline_min_s=[Math]::Round($old[0],3)
            baseline_max_s=[Math]::Round($old[4],3)
            candidate_min_s=[Math]::Round($new[0],3)
            candidate_max_s=[Math]::Round($new[4],3)
        }
    }
}
