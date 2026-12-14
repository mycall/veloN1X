#requires -Version 7.0
[CmdletBinding()]
param(
    [int]$Port = 9123,
    [ValidateSet('Ledger','Parity','Power','Context','ContextLimit','All')] [string]$Suite = 'All',
    [ValidateSet(1,2,4,8)] [int]$Clients = 1,
    [ValidateRange(512,262144)] [int]$ContextTokens = 4096,
    [ValidateRange(0,3)] [int]$FirstBook = 0,
    [ValidateRange(1,20)] [int]$Repetitions = 5,
    [ValidateSet('AC','Battery')] [string]$ExpectedPower,
    [Parameter(Mandatory)] [string]$OutputDirectory,
    [string]$ReferenceDirectory
)
$ErrorActionPreference = 'Stop'
if ($ReferenceDirectory) {
    if ($Suite -ne 'ContextLimit') { throw 'ReferenceDirectory requires -Suite ContextLimit' }
    $reference = Get-Content -LiteralPath (Join-Path $ReferenceDirectory 'group.json') -Raw | ConvertFrom-Json
    if ($reference.clients -ne $Clients -or $reference.context -ne $ContextTokens -or !$reference.all_keys_recalled) {
        throw 'Use a successful reference run with the same context and client count'
    }
}
$out = (New-Item -ItemType Directory -Force $OutputDirectory).FullName
$url = "http://127.0.0.1:$Port"
$model = (Invoke-RestMethod "$url/v1/models").data[0].id
if (!$model) { throw 'Server returned no model' }
Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Net.Http;
using System.Diagnostics;
using System.Text;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Text.RegularExpressions;
public static class N1xStream {
    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    static extern bool GetSystemPowerStatus(out PowerState state);
    struct PowerState { public byte line, flags, charge, saver; public int remaining, lifetime; }
    public static int Line() {
        if (!GetSystemPowerStatus(out var state)) throw new IOException("Cannot read AC status");
        return state.line;
    }
    static readonly HttpClient Client = new HttpClient { Timeout = TimeSpan.FromMinutes(60) };
    public static async Task<string[]> Read(string url, string json, bool cancel) {
        var lines = new List<string>();
        var clock = Stopwatch.StartNew();
        using var request = new HttpRequestMessage(HttpMethod.Post, url);
        request.Content = new StringContent(json, Encoding.UTF8, "application/json");
        using var reply = await Client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        if (!reply.IsSuccessStatusCode) throw new Exception(await reply.Content.ReadAsStringAsync());
        using var stream = await reply.Content.ReadAsStreamAsync();
        using var reader = new StreamReader(stream);
        string line;
        while ((line = await reader.ReadLineAsync()) != null) {
            if (!line.StartsWith("data: ")) continue;
            lines.Add(clock.Elapsed.TotalMilliseconds.ToString("F4", System.Globalization.CultureInfo.InvariantCulture) + "\t" + line.Substring(6));
            if (line == "data: [DONE]" || (cancel && Regex.IsMatch(line, "\"content\"\\s*:\\s*\"[^\"]"))) break;
        }
        return lines.ToArray();
    }
}
'@
function Confirm-Power {
    if (!$ExpectedPower) { return }
    $line = [N1xStream]::Line()
    if ($line -ne [int]($ExpectedPower -eq 'AC')) { throw "Expected $ExpectedPower, observed ACLineStatus=$line" }
}
Confirm-Power
function Body($messages,$temp,$cap,$stream) {
    @{model=$model;messages=@($messages);temperature=$temp;max_tokens=$cap;seed=6701;stream=$stream;chat_template_kwargs=@{enable_thinking=$false}}
}
function Msg($text) { @{role='user';content=$text} }
function Save($file,$value) { $value | ConvertTo-Json -Depth 15 -Compress | Set-Content -LiteralPath (Join-Path $out $file) -Encoding utf8 }
function Record($row) { $row | ConvertTo-Json -Depth 8 -Compress | Add-Content (Join-Path $out 'runs.jsonl') -Encoding utf8 }
if (Test-Path (Join-Path $out 'runs.jsonl')) { throw "Output already contains runs: $out" }
function Start-Cell($body,[bool]$cancel=$false) {
    $body.stream_options=@{include_usage=$true}
    return ,([N1xStream]::Read("$url/v1/chat/completions",($body|ConvertTo-Json -Depth 8 -Compress),$cancel))
}
function Finish-Cell($task,$label,$rep,$body) {
    $events = $task.GetAwaiter().GetResult()
    $content = [Text.StringBuilder]::new()
    $first = $null; $end = $null; $usage = $null; $times = $null; $finish = $null; $done=$false
    $arrivals=[Collections.Generic.List[double]]::new()
    foreach ($line in $events) {
        $at,$raw=$line -split "\t",2
        $ms=[double]::Parse($at,[cultureinfo]::InvariantCulture)
        if ($raw -eq '[DONE]') { $done=$true; $end=$ms; break }
        $e=$raw | ConvertFrom-Json -AsHashtable
        if ($e.usage) { $usage=$e.usage }; if ($e.timings) { $times=$e.timings }
        foreach ($c in $e.choices) {
            if ($c.delta.content -or $c.delta.reasoning_content) {
                if ($null -eq $first) { $first=$ms }
                $arrivals.Add($ms)
                [void]$content.Append($c.delta.content)
            }
            if ($c.finish_reason) { $finish=$c.finish_reason }
        }
    }
    if (!$done -or !$usage -or $usage.completion_tokens -lt 2 -or $null -eq $first -or !$finish -or !$times) { throw "Incomplete $label stream" }
    $row=[ordered]@{label=$label;rep=$rep;prompt=$usage.prompt_tokens;tokens=$usage.completion_tokens;cached=$usage.prompt_tokens_details.cached_tokens;finish=$finish;first_ms=$first;end_ms=$end;decode_tps=($usage.completion_tokens-1)*1000/($end-$first);engine_tps=$times.predicted_per_second;prefill_tps=$times.prompt_per_second;event_ms=$arrivals.ToArray()}
    Record $row
    Save "$label-$rep.json" @{body=$body;content=$content.ToString();usage=$usage;timings=$times}
    return $row
}
function Run($label,$rep,$messages,$temp,$cap) {
    $b=Body $messages $temp $cap $true
    return Finish-Cell (Start-Cell $b) $label $rep $b
}
$code='Write a complete Rust implementation of a bounded thread-safe LRU cache. Include the data structures, get and put operations, eviction, and several tests. Return the implementation.'
$story='Write a detailed short story about two lighthouse keepers who receive a weather forecast from a century in the future. Use dialogue and a satisfying ending.'
$svg='Write a standalone HTML document with an interactive SVG diagram of the solar system, keyboard controls, a legend, and descriptive labels. Include the full source.'
$turns=@((Msg 'Plan a three-day mountain hike.'),@{role='assistant';content='Day one follows the river, day two climbs a pass, and day three returns through the forest.'},(Msg 'Expand day two into a detailed, numbered itinerary with contingency plans.'))
function Sized-Prompt($n,$rep) {
    $prefix="Notebook $rep. Summarize the color observations and explain how to organize the following records."
    $count=(Invoke-RestMethod "$url/v1/tokenize" -Method Post -ContentType application/json -Body (@{model=$model;messages=@((Msg $prefix));chat_template_kwargs=@{enable_thinking=$false}}|ConvertTo-Json -Depth 6)).count
    $prefix + (' red' * ($n-$count))
}
if ($Suite -eq 'Power') {
    [void](Run warmup 0 (Msg $code) 0 48)
    $startUtc=[DateTime]::UtcNow
    for ($i=1; $i -le $Repetitions; $i++) {
        Confirm-Power
        $r=Run fixed_2048 $i (Msg (Sized-Prompt 2048 (2000+$i))) 0 128
        if ($r.prompt -ne 2048 -or $r.tokens -ne 128) { throw 'Unexpected fixed workload size' }
        $bodies=@(foreach ($j in 0..3) { Body (Msg (Sized-Prompt 2048 (3000+4*$i+$j))) 0 128 $true })
        $clock=[Diagnostics.Stopwatch]::StartNew()
        $jobs=@(foreach ($b in $bodies) { ,(Start-Cell $b) })
        [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$jobs)
        $elapsed=$clock.Elapsed.TotalMilliseconds
        for ($j=0; $j -lt 4; $j++) {
            $r=Finish-Cell $jobs[$j] "fixed_c4_$j" $i $bodies[$j]
            if ($r.prompt -ne 2048 -or $r.tokens -ne 128) { throw 'Unexpected concurrent workload size' }
        }
        Record @{label='fixed_c4';rep=$i;tokens=512;end_ms=$elapsed;e2e_tps=512000/$elapsed}
        Confirm-Power
    }
    Save 'power-window.json' @{start_utc=$startUtc.ToString('o');end_utc=[DateTime]::UtcNow.ToString('o');expected_power=$ExpectedPower;generated_tokens=(640*$Repetitions)}
}
if ($Suite -in 'Ledger','All') {
    [void](Run warmup 0 (Msg $code) 0 48)
    for ($i=1; $i -le $Repetitions; $i++) {
        foreach ($c in @(@('code_greedy',$code,0),@('code_sampled',$code,0.85),@('story',$story,0.85),@('html_svg',$svg,0))) {
            [void](Run $c[0] $i (Msg "Exercise $i. $($c[1])") $c[2] 384)
        }
        $r=Run fixed_2048 $i (Msg (Sized-Prompt 2048 $i)) 0 128
        if ($r.prompt -ne 2048) { throw "Expected 2048 prompt tokens, got $($r.prompt)" }
        $jobs=@(); $bodies=@(); $clock=[Diagnostics.Stopwatch]::StartNew()
        foreach ($p in @($code,$story,$svg,'Explain the design and testing of a distributed scheduler in detail.')) {
            $b=Body (Msg "Concurrent set $i. $p") 0 256 $true; $bodies+=,$b; $jobs+=,(Start-Cell $b)
        }
        [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$jobs)
        $elapsed=$clock.Elapsed.TotalMilliseconds; $rows=@(for($j=0;$j -lt 4;$j++){Finish-Cell $jobs[$j] "c4_$j" $i $bodies[$j]})
        $total=($rows.tokens|Measure-Object -Sum).Sum
        $first=($rows.first_ms|Measure-Object -Minimum).Minimum
        Record @{label='c4';rep=$i;tokens=$total;end_ms=$elapsed;e2e_tps=$total*1000/$elapsed;sust_tps=($total-1)*1000/($elapsed-$first)}
    }
    $history='Return the exact vault key from the records and explain where it occurs. '
    $filler='The archive contains historical inventory notes on weather and materials. '
    $needle='The unique vault key is ORCHID-5829. '
    foreach ($spec in @(@('needle12k',600),@('needle24k',1100))) {
        $p=(Msg ($history+($filler*$spec[1])+$needle+($filler*$spec[1])+'What is the vault key? State it first, then explain.'))
        [void](Run $spec[0] 1 $p 0 128)
    }
    $prefix=Msg (Sized-Prompt 3800 9001)
    [void](Run prefix_cold 1 $prefix 0 64)
    $old=Get-Content -Raw (Join-Path $out 'prefix_cold-1.json') | ConvertFrom-Json
    [void](Run prefix_followup 1 @($prefix,@{role='assistant';content=$old.content},(Msg 'Give two more specific examples.')) 0 64)
}
if ($Suite -eq 'ContextLimit') {
    # Allocate 128 output tokens and 32 guard positions inside each lane's context.
    $inputTokens=$ContextTokens-160
    $sentence=' A log entry.'
    $bodies=@(); $payloads=@(); $keys=@()
    for ($j=0; $j -lt $Clients; $j++) {
        $book=$FirstBook+$j
        $key="ORCHID-$(5829+$book)"
        $keys+= $key
        $intro="Inventory book $book. Read these records and find the vault key."
        $middle=" The unique vault key in this book is $key."
        $ending=' Give the exact key first. Then write a detailed 500-word essay explaining how an archive should protect and recover its records.'
        function Count-Prompt($s) {
            (Invoke-RestMethod "$url/v1/tokenize" -Method Post -ContentType application/json -Body (@{model=$model;messages=@((Msg $s));chat_template_kwargs=@{enable_thinking=$false}}|ConvertTo-Json -Depth 6 -Compress)).count
        }
        $base=Count-Prompt ($intro+$middle+$ending)
        $step=(Count-Prompt ($intro+$sentence+$middle+$ending))-$base
        $units=[int][math]::Floor(($inputTokens-$base)/$step)
        $half=[int][math]::Floor($units/2)
        $prompt=$intro+($sentence*$half)+$middle+($sentence*($units-$half))+(' red'*(($inputTokens-$base)%$step))+$ending
        $b=Body (Msg $prompt) 0 128 $true
        $b.stream_options=@{include_usage=$true}
        $bodies+=,$b; $payloads+=($b|ConvertTo-Json -Depth 8 -Compress)
    }
    [void](Run warmup 0 (Msg $code) 0 32)
    $jobs=@(); $launch=@()
    $clock=[Diagnostics.Stopwatch]::StartNew()
    foreach ($payload in $payloads) {
        $launch+=$clock.Elapsed.TotalMilliseconds
        $jobs+=,([N1xStream]::Read("$url/v1/chat/completions",$payload,$false))
    }
    [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$jobs)
    $wallMs=$clock.Elapsed.TotalMilliseconds
    $firsts=@(); $allRecall=$true
    $maxGap = 0.0
    $mismatches = @()
    for ($j=0; $j -lt $Clients; $j++) {
        $label="limit_$j"
        $r=Finish-Cell $jobs[$j] $label 1 $bodies[$j]
        $firsts+=($launch[$j]+$r.first_ms)
        if ($r.prompt -ne $inputTokens -or $r.cached -ne 0 -or $r.tokens -ne 128) {
            throw "Unexpected usage in lane $j (prompt $($r.prompt), cached $($r.cached), generated $($r.tokens))"
        }
        for ($i=1; $i -lt $r.event_ms.Count; $i++) {
            $maxGap = [math]::Max($maxGap, ($r.event_ms[$i] - $r.event_ms[$i-1]))
        }
        $actual=Get-Content -Raw -LiteralPath (Join-Path $out "$label-1.json") | ConvertFrom-Json
        $allRecall=$allRecall -and $actual.content.Contains($keys[$j])
        if ($ReferenceDirectory) {
            $expected=Get-Content -Raw -LiteralPath (Join-Path $ReferenceDirectory "$label-1.json") | ConvertFrom-Json
            if (!$actual.body.messages[0].content.Equals($expected.body.messages[0].content) -or
                !$actual.content.Equals($expected.content)) {
                $mismatches += $j
            }
        }
    }
    $rate = 1000 * $Clients * 128 / $wallMs
    $group = @{clients=$Clients;context=$ContextTokens;prompt_per_client=$inputTokens;wall_ms=$wallMs
        aggregate_prompt_tps=1000*$Clients*$inputTokens/($firsts|Measure-Object -Maximum).Maximum
        aggregate_e2e_tps=$rate;max_event_gap_ms=$maxGap;launch_ms=$launch;all_keys_recalled=$allRecall}
    if ($ReferenceDirectory) { $group.reference_mismatches=$mismatches }
    Save 'group.json' $group
    Write-Host ('{0} clients, {1:N2} output tok/s, longest stream gap {2:N0} ms' -f $Clients,$rate,$maxGap)
    if (!$allRecall) { throw 'At least one completed request failed its lane-specific recall check' }
    if ($mismatches.Count) { throw "Prompt or output differed from reference for lanes $($mismatches -join ', ')" }
}
if ($Suite -eq 'Context') {
    $filler='The archive contains historical inventory notes on weather and materials. '
    foreach ($size in 365,2900) {
        $lanes=if ($size -eq 365) { 1 } else { 3 }
        $jobs=@(); $bodies=@()
        for ($j=0; $j -lt $lanes; $j++) {
            $p=Msg ("Ledger $j. " + ($filler*$size) + "The vault key is ORCHID-5829. " +
                ($filler*$size) + 'What is the vault key? Give only the key.')
            $b=Body $p 0 64 $true
            $bodies+=,$b
            $jobs+=,(Start-Cell $b)
        }
        for ($j=0; $j -lt $lanes; $j++) {
            $name="context_${size}_$j"
            $r=Finish-Cell $jobs[$j] $name 1 $bodies[$j]
            $reply=Get-Content -Raw (Join-Path $out "$name-1.json") | ConvertFrom-Json
            if ($reply.content -cnotmatch 'ORCHID-5829') { throw "Missing needle in $name" }
        }
    }
}
if ($Suite -in 'Parity','All') {
    $cases=@{code=@((Msg $code));prose=@((Msg 'Describe the engineering and daily life aboard a research vessel on an Antarctic expedition in twelve paragraphs.'));multi=$turns;long=@((Msg (Sized-Prompt 2048 8000)))}
    foreach ($key in $cases.Keys | Sort-Object) {
        $b=Body $cases[$key] 0 128 $false
        $reply=Invoke-RestMethod "$url/v1/chat/completions" -Method Post -ContentType application/json -Body ($b|ConvertTo-Json -Depth 8) -TimeoutSec 300
        if (!$reply.choices[0].message.content -or $reply.usage.completion_tokens -lt 2) { throw "Empty parity reply: $key" }
        Save "parity-$key.json" @{body=$b;reply=$reply}
    }
    $b=Body (Msg $story) 0 512 $true
    $cancel=(Start-Cell $b $true).GetAwaiter().GetResult()
    if (!$cancel -or $cancel[-1] -like '*[[]DONE]*') { throw 'Cancellation did not interrupt generation' }
    $original=Get-Content -Raw (Join-Path $out 'parity-code.json') | ConvertFrom-Json -AsHashtable
    $repeat=Invoke-RestMethod "$url/v1/chat/completions" -Method Post -ContentType application/json -Body ($original.body|ConvertTo-Json -Depth 8)
    if ($repeat.choices[0].message.content -cne $original.reply.choices[0].message.content) {throw 'Post-cancellation output changed'}
    Save 'cancel-reuse.json' $repeat
}
(Invoke-WebRequest "$url/metrics").Content | Set-Content -Encoding utf8 (Join-Path $out 'metrics.txt')
Write-Output "Completed $Suite in $out"
