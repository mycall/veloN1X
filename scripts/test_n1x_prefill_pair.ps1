#requires -Version 7.0
<#
On identical idle native DotH boots, set --n1x-prefill-pair off, then on. Use
--max-batch 3 --max-seq-len 8192 --max-tokens 256 --graph-precapture on
--lane-pack on --spec-lanes-max 0 --prefill-chunk 512 --prefill-interleave 2
--prefix-cache off --dump-tokens. Redirect each server's stderr to its own file.
Run with -Mode Off -TokenLog off.log -OutputPath off.json, then
-Mode On -TokenLog on.log -OutputPath on.json -ReferencePath off.json.
For chunk-size comparisons keep packing on in both boots, select
--chunked-prefill auto, cap512 or sarathi, and use -Mode Chunk for both receipts.
Pass the first Chunk receipt with -ReferencePath to check exact output.
#>
[CmdletBinding()]
param(
    [ValidateRange(1,65535)] [int]$Port = 9000,
    [Parameter(Mandatory)] [ValidateSet('Off','On','Chunk')] [string]$Mode,
    [Parameter(Mandatory)] [string]$TokenLog,
    [Parameter(Mandatory)] [string]$OutputPath,
    [string]$ReferencePath
)
$ErrorActionPreference = 'Stop'
if ($Mode -eq 'On' -and !$ReferencePath) { throw 'Supply the Off receipt with -ReferencePath.' }
if (Test-Path -LiteralPath $OutputPath) { throw "Receipt already exists: $OutputPath" }
$null = Get-Item -LiteralPath $TokenLog -ErrorAction Stop

if (!('N1xPairStream' -as [type])) {
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

public sealed class N1xPairStream {
    static readonly HttpClient client = new HttpClient();
    static double Now() => Stopwatch.GetTimestamp() * (1000.0 / Stopwatch.Frequency);
    readonly TaskCompletionSource<bool> ready = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
    public Task Ready => ready.Task;
    public Task Done { get; }
    public List<double> Arrivals { get; } = new List<double>();
    public StringBuilder Content { get; } = new StringBuilder();
    public string Id, Finish;
    public int PromptTokens, CompletionTokens, Cached;
    public double Started { get; } = Now();
    public double Finished { get; private set; }
    public N1xPairStream(string url, string json) { Done = Read(url, json); }

    async Task Read(string url, string json) {
        try {
            using var request = new HttpRequestMessage(HttpMethod.Post, url);
            request.Content = new StringContent(json, Encoding.UTF8, "application/json");
            using var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode) throw new IOException(await response.Content.ReadAsStringAsync().ConfigureAwait(false));
            using var reader = new StreamReader(await response.Content.ReadAsStreamAsync().ConfigureAwait(false));
            string line;
            while ((line = await reader.ReadLineAsync().ConfigureAwait(false)) != null) {
                if (!line.StartsWith("data: ")) continue;
                double at = Now();
                string data = line.Substring(6);
                if (data == "[DONE]") {
                    if (Arrivals.Count == 0 || CompletionTokens < 1 || (Finish != "stop" && Finish != "length"))
                        throw new IOException("Incomplete stream or unexpected finish: " + Finish);
                    Finished = at;
                    return;
                }
                using var doc = JsonDocument.Parse(data);
                var root = doc.RootElement;
                if (root.TryGetProperty("error", out var error)) throw new IOException(error.ToString());
                Id = root.GetProperty("id").GetString();
                if (root.TryGetProperty("usage", out var usage) && usage.ValueKind == JsonValueKind.Object) {
                    PromptTokens = usage.GetProperty("prompt_tokens").GetInt32();
                    CompletionTokens = usage.GetProperty("completion_tokens").GetInt32();
                    Cached = usage.GetProperty("prompt_tokens_details").GetProperty("cached_tokens").GetInt32();
                }
                foreach (var choice in root.GetProperty("choices").EnumerateArray()) {
                    if (choice.TryGetProperty("finish_reason", out var reason) && reason.ValueKind == JsonValueKind.String)
                        Finish = reason.GetString();
                    if (choice.GetProperty("delta").TryGetProperty("content", out var content) && content.ValueKind == JsonValueKind.String) {
                        string value = content.GetString();
                        if (value.Length == 0) continue;
                        Content.Append(value);
                        Arrivals.Add(at);
                        ready.TrySetResult(true);
                    }
                }
            }
            throw new IOException("Stream ended before [DONE].");
        } catch (Exception e) {
            ready.TrySetException(e);
            throw;
        }
    }
}
'@
}

$url = "http://127.0.0.1:$Port"
$model = (Invoke-RestMethod "$url/v1/models").data[0].id
function Read-Counters {
    $metrics = (Invoke-WebRequest "$url/metrics").Content
    $keys = [ordered]@{
        packed = 'velogb10_lane_pack_rounds_total{arm="packed"}'
        nested = 'velogb10_lane_pack_prefill_rounds_total'
        nestedSteps = 'velogb10_prefill_interleave_steps_total'
        prefillSkips = 'velogb10_lane_pack_skip_total{reason="prefill"}'
        disabled = 'velogb10_lane_pack_disabled'
    }
    $result = @{}
    foreach ($k in $keys.Keys) {
        $m = [regex]::Match($metrics, '(?m)^' + [regex]::Escape($keys[$k]) + ' (\d+)\r?$')
        if (!$m.Success) { throw "Missing server metric $($keys[$k])" }
        $result[$k] = [long]$m.Groups[1].Value
    }
    return $result
}

function Token-Ids($stream) {
    $pattern = '\[gen-ids\].* id=' + [regex]::Escape($stream.Id) + ' n=(\d+) ids=\[([\d, ]+)\]'
    $hit = Select-String -LiteralPath $TokenLog -Pattern $pattern | Select-Object -Last 1
    if (!$hit) { throw "Missing streamed --dump-tokens trace for $($stream.Id) in $TokenLog" }
    $m = $hit.Matches[0]
    $ids = [uint32[]]$m.Groups[2].Value.Split(',')
    if ($ids.Count -ne [int]$m.Groups[1].Value -or $ids.Count -ne $stream.CompletionTokens) {
        throw "Token trace length disagrees with stream usage for $($stream.Id)"
    }
    return ,$ids
}

$prompts = @(
    'Write a complete Rust implementation of a bounded thread-safe LRU cache, including constructors, get, put, eviction, and unit tests. Provide all the code.',
    'Write a 900-word field report on native wetland birds, describing their calls, nesting habits, feeding behavior, and migration. Include examples for ten species.',
    ('The archive passphrase is MARBLE. The padding follows.' + (' red' * 4096) + '. End of padding. Return only the archive passphrase from the beginning.')
)
$requests = @(for ($i=0; $i -lt 3; $i++) {
    [ordered]@{model=$model;messages=@(@{role='user';content=$prompts[$i]});temperature=0;seed=6701
        max_tokens=@(256,256,16)[$i];presence_penalty=0;frequency_penalty=0;repetition_penalty=1
        stream=$true;stream_options=@{include_usage=$true};chat_template_kwargs=@{enable_thinking=$false}}
})
function Start-Stream($body) {
    return [N1xPairStream]::new("$url/v1/chat/completions", ($body | ConvertTo-Json -Depth 7 -Compress))
}
$initial = Read-Counters
$incumbents = @((Start-Stream $requests[0]), (Start-Stream $requests[1]))
if (![Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]@($incumbents[0].Ready, $incumbents[1].Ready), 120000)) {
    throw 'Timed out waiting for both incumbents to emit visible content.'
}
if ($incumbents[0].Done.IsCompleted -or $incumbents[1].Done.IsCompleted) { throw 'An incumbent finished before the joiner started.' }
$joiner = Start-Stream $requests[2]
$streams = @($incumbents) + @($joiner)
if (![Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]@($streams.Done), 300000)) { throw 'Three-stream test timed out.' }
$delta = Read-Counters
foreach ($k in @($delta.Keys)) { $delta[$k] -= $initial[$k] }
if ($initial.disabled -ne 0 -or $delta.disabled -ne 0 -or $delta.nestedSteps -le 0 -or $delta.packed -le 0) {
    throw "Required serving arms did not run: $($delta | ConvertTo-Json -Compress)"
}
if (($Mode -eq 'Off' -and ($delta.nested -ne 0 -or $delta.prefillSkips -lt 2)) -or
    ($Mode -ne 'Off' -and $delta.nested -le 0)) { throw "Unexpected nested packing for ${Mode}: $($delta | ConvertTo-Json -Compress)" }
if ($joiner.Content.ToString() -cnotmatch '\bMARBLE\b') { throw "Joiner lost its passphrase: $($joiner.Content)" }

$rows = @(for ($i=0; $i -lt 3; $i++) {
    $s = $streams[$i]
    if ($s.Cached -ne 0) { throw 'Use --prefix-cache off for both arms.' }
    $gaps = [Collections.Generic.List[double]]::new()
    if ($i -lt 2) {
        if ($s.Arrivals[0] -gt $joiner.Started -or $s.Arrivals[-1] -le $joiner.Arrivals[0]) { throw "Incumbent $i did not span the joining prefill." }
        for ($j=1; $j -lt $s.Arrivals.Count; $j++) {
            # Full consecutive-content gap if any part of that gap overlaps the joiner's wait.
            if ($s.Arrivals[$j] -gt $joiner.Started -and $s.Arrivals[$j-1] -lt $joiner.Arrivals[0]) {
                $gaps.Add($s.Arrivals[$j] - $s.Arrivals[$j-1])
            }
        }
        $gaps.Sort()
    }
    [ordered]@{name=@('incumbent_code','incumbent_birds','joiner')[$i];id=$s.Id;request=$requests[$i];content=$s.Content.ToString()
        prompt_tokens=$s.PromptTokens;completion_tokens=$s.CompletionTokens;finish=$s.Finish;ids=(Token-Ids $s)
        ttft_ms=$s.Arrivals[0]-$s.Started;max_joining_gap_ms=$(if ($gaps.Count) { $gaps[$gaps.Count-1] })
        joining_gap_count=$gaps.Count
        p95_joining_gap_ms=$(if ($gaps.Count) { $gaps[[int][Math]::Ceiling(0.95*$gaps.Count)-1] })}
})
$lastFinished = ($streams.Finished | Measure-Object -Maximum).Maximum
$receipt = [ordered]@{mode=$Mode;counters=$delta;streams=$rows;wall_ms=$lastFinished - $incumbents[0].Started}
$receipt | ConvertTo-Json -Depth 9 | Set-Content -LiteralPath $OutputPath -Encoding utf8
if ($Mode -eq 'On' -or ($Mode -eq 'Chunk' -and $ReferencePath)) {
    $ref = Get-Content -Raw -LiteralPath $ReferencePath | ConvertFrom-Json
    $referenceMode = if ($Mode -eq 'On') { 'Off' } else { 'Chunk' }
    if ($ref.mode -ne $referenceMode -or $ref.streams.Count -ne 3 -or $ref.counters.nestedSteps -le 0 -or
        ($Mode -eq 'On' -and $ref.counters.nested -ne 0) -or
        ($Mode -eq 'Chunk' -and $ref.counters.nested -le 0)) { throw "Invalid $referenceMode receipt." }
    for ($i=0; $i -lt 3; $i++) {
        $a=$ref.streams[$i]; $b=$rows[$i]
        if ($a.name -ne $b.name -or $a.finish -ne $b.finish -or $a.prompt_tokens -ne $b.prompt_tokens -or
            $a.content -cne $b.content -or ($a.ids -join ',') -cne ($b.ids -join ',')) { throw "$($b.name) output or token IDs differ from the reference." }
        if ($a.request.model -cne $b.request.model -or $a.request.messages[0].content -cne $b.request.messages[0].content -or
            $a.request.max_tokens -ne $b.request.max_tokens) { throw "$($b.name) request differs from the reference." }
    }
    Write-Host ("$referenceMode -> ${Mode}: joiner TTFT {0:N0} -> {1:N0} ms, max joining gaps {2:N0} -> {3:N0} and {4:N0} -> {5:N0} ms. All 3 token traces match." -f
        $ref.streams[2].ttft_ms,$rows[2].ttft_ms,$ref.streams[0].max_joining_gap_ms,$rows[0].max_joining_gap_ms,$ref.streams[1].max_joining_gap_ms,$rows[1].max_joining_gap_ms)
}
Write-Host "$Mode completed with $($delta.nested) nested packed rounds and $($delta.nestedSteps) interleaved steps. Receipt: $OutputPath"
