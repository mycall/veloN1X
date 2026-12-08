#requires -Version 7.0
[CmdletBinding()]
param(
    [int]$Port = 9123,
    [ValidateRange(352,261984)][int[]]$PromptTokens = @(512,2048,16384),
    [ValidateRange(1,20)][int]$Repetitions = 3,
    [ValidateSet('AC','Battery')][string]$ExpectedPower,
    [Parameter(Mandatory)][string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
$out = (New-Item -ItemType Directory -Force $OutputDirectory).FullName
if (Get-ChildItem -LiteralPath $out -Force | Select-Object -First 1) { throw "Expected an empty directory: $out" }
$bench = Join-Path $PSScriptRoot 'bench_n1x.ps1'
$common = @{Suite='ContextLimit';Port=$Port}
if ($ExpectedPower) { $common.ExpectedPower=$ExpectedPower }

# Exercise the four-lane decode path before timing the rotated width orders.
& $bench @common -Clients 4 -ContextTokens 672 -OutputDirectory (Join-Path $out 'warmup')
$widths = @(1,2,4)
for ($rep=0; $rep -lt $Repetitions; $rep++) {
    for ($i=0; $i -lt $PromptTokens.Count; $i++) {
        $tokens = $PromptTokens[($i+$rep) % $PromptTokens.Count]
        for ($j=0; $j -lt $widths.Count; $j++) {
            $width = $widths[($rep+$j) % $widths.Count]
            $waves = @(for ($firstBook=0; $firstBook -lt 4; $firstBook+=$width) {
                $dir = Join-Path $out "p$tokens-c$width-r$($rep+1)"
                # ContextLimit reserves 128 output tokens and 32 guard positions.
                if ($firstBook) { $dir += "-book$firstBook" }
                & $bench @common -FirstBook $firstBook -Clients $width -ContextTokens ($tokens+160) -OutputDirectory $dir | Out-Host
                $group = Get-Content -Raw "$dir/group.json" | ConvertFrom-Json
                $rows = @(Get-Content "$dir/runs.jsonl" | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object label -like 'limit_*')
                if ($rows.Count -ne $width -or !$group.all_keys_recalled) { throw "Incomplete group in $dir" }
                $starts = @()
                $ends = @()
                for ($lane=0; $lane -lt $width; $lane++) {
                    $r = $rows[$lane]
                    if ($r.label -ne "limit_$lane" -or $r.prompt -ne $tokens -or $r.tokens -ne 128 -or
                        $r.finish -ne 'length' -or $null -eq $r.cached -or $r.cached -ne 0) {
                        throw "Unexpected usage in $dir lane $lane"
                    }
                    $starts += $group.launch_ms[$lane]+$r.first_ms
                    $ends += $group.launch_ms[$lane]+$r.end_ms
                }
                $first = ($starts | Measure-Object -Minimum).Minimum
                $last = ($ends | Measure-Object -Maximum).Maximum
                [pscustomobject][ordered]@{
                    prompt_per_client=$tokens
                    clients=$width
                    round=$rep+1
                    first_book=$firstBook
                    completion_per_client=128
                    aggregate_prefill_tok_s=$group.aggregate_prompt_tps
                    aggregate_streamed_decode_tok_s=(128*$width-1)*1000/($last-$first)
                    end_to_end_output_tok_s=128*$width*1000/$group.wall_ms
                    slowest_client_decode_tok_s=($rows | Measure-Object decode_tps -Minimum).Minimum
                    last_first_content_ms=($starts | Measure-Object -Maximum).Maximum
                    decode_span_ms=$last-$first
                    wall_ms=$group.wall_ms
                }
            })
            $waves | Export-Csv -Append (Join-Path $out 'waves.csv')
            $decodeMs = ($waves | Measure-Object decode_span_ms -Sum).Sum
            $wallMs = ($waves | Measure-Object wall_ms -Sum).Sum
            $prefillMs = ($waves | Measure-Object last_first_content_ms -Sum).Sum
            [pscustomobject][ordered]@{
                prompt_per_client=$tokens
                clients=$width
                round=$rep+1
                aggregate_prefill_tok_s=4*$tokens*1000/$prefillMs
                aggregate_streamed_decode_tok_s=(512-$waves.Count)*1000/$decodeMs
                end_to_end_output_tok_s=512000/$wallMs
                slowest_client_decode_tok_s=($waves | Measure-Object slowest_client_decode_tok_s -Minimum).Minimum
                last_first_content_ms=($waves | Measure-Object last_first_content_ms -Maximum).Maximum
            } | Export-Csv -Append (Join-Path $out 'rounds.csv')
        }
    }
}
