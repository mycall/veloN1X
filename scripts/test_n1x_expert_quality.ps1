[CmdletBinding()]
param(
    [ValidateRange(1,65535)] [int] $Port = 9000,
    [Parameter(Mandatory)] [string] $OutputFile,
    [string] $ReferenceFile,
    [string] $TokenLog,
    [string] $ReferenceLog,
    [switch] $RequireConcurrentPaths,
    [switch] $Thinking
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Net.Http
$url = "http://127.0.0.1:$Port"
$handler = [Net.Http.HttpClientHandler]::new()
$handler.MaxConnectionsPerServer = 4
$client = [Net.Http.HttpClient]::new($handler)
$client.Timeout = [TimeSpan]::FromMinutes(5)
$model = (Invoke-RestMethod "$url/v1/models").data[0].id
$cap = if ($Thinking) { 512 } else { 192 }
$background = 'The depot filed a routine status report. ' * 420
$cases = @(
    @{name='squares'; prompt='List the squares of the integers 1 through 20 in order. Return only a JSON array of numbers.'; answer='[1,4,9,16,25,36,49,64,81,100,121,144,169,196,225,256,289,324,361,400]'}
    @{name='ledger'; prompt=("Blue depot has 37 tags. Amber has 81. " + $background + 'Blue shipped 9 tags and then received 5. How many tags does Blue have now? Answer with just the integer.'); answer='33'}
    @{name='code'; prompt='A stack starts empty. For each digit of 31412, push the digit if the stack is empty or its top differs from the digit. Otherwise pop. Finally pop once. Return the stack from bottom to top as a JSON array of numbers, with no commentary.'; answer='[3,1,4,1]'}
    @{name='order'; prompt='Ari finished before Bea. Cid finished after Bea. Dee finished before Ari. Who was second? Reply with only the name.'; answer='Ari'}
    @{name='update'; prompt='Initial assignment: silver=K73, copper=T95. Only silver was revised to B62. Give the current values for silver and copper, in that order, separated by a comma. No other text.'; answer='B62,T95'}
    @{name='set'; prompt='From [11,14,18,21,27,32] keep numbers divisible by three and odd. Return only a JSON array in original order.'; answer='[21,27]'}
    @{name='units'; prompt='A tank holds 2.4 litres. You pour out three cups of 175 millilitres each. How many millilitres remain? Respond only with the integer.'; answer='1875'}
    @{name='logic'; prompt='Only items that are both red and triangular pass a filter. Item J is red and square. Item K is blue and triangular. Item L is red and triangular. Which item passes? Return only the letter.'; answer='L'}
)
function Get-Counter($metrics, $pattern) {
    $match = [regex]::Match($metrics, "(?m)^" + $pattern + ' ([0-9]+)\s*$')
    if (!$match.Success) { throw "Missing metric $pattern" }
    [long]$match.Groups[1].Value
}
$packedMetric = 'velogb10_lane_pack_rounds_total\{arm="packed"\}'
$interleaveMetric = 'velogb10_prefill_interleave_steps_total'
$rows = @()
$failures = @()
function Get-TokenTrace($log, $row) {
    $pattern = '\[gen-ids\].* id=' + [regex]::Escape($row.id) + ' n=(\d+) ids=\[([\d, ]+)\]'
    $entry = Select-String -LiteralPath $log -Pattern $pattern | Select-Object -Last 1
    if (!$entry) { throw "Missing token trace for $($row.name) in $log" }
    $match = $entry.Matches[0]
    $trace = $match.Groups[2].Value -replace ' ',''
    if ([int]$match.Groups[1].Value -ne $row.tokens -or $trace.Split(',').Count -ne $row.tokens) {
        throw "Incomplete token trace for $($row.name) in $log"
    }
    $trace
}
if (($TokenLog -or $ReferenceLog) -and !($TokenLog -and $ReferenceLog -and $ReferenceFile)) {
    throw 'Token comparison requires -TokenLog, -ReferenceLog and -ReferenceFile'
}
try {
    $before = $client.GetStringAsync("$url/metrics").GetAwaiter().GetResult()
    for ($wave=0; $wave -lt $cases.Count; $wave+=4) {
        $pending = foreach ($case in $cases[$wave..($wave+3)]) {
            $body = @{model=$model; messages=@(@{role='user'; content=$case.prompt}); temperature=0; seed=6701
                      max_tokens=$cap; chat_template_kwargs=@{enable_thinking=[bool]$Thinking}} | ConvertTo-Json -Compress -Depth 6
            $content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
            [pscustomobject]@{case=$case; content=$content; task=$client.PostAsync("$url/v1/chat/completions",$content)}
        }
        foreach ($request in $pending) {
            $reply = $request.task.GetAwaiter().GetResult()
            try {
                [void]$reply.EnsureSuccessStatusCode()
                $data = $reply.Content.ReadAsStringAsync().GetAwaiter().GetResult() | ConvertFrom-Json
            } finally { $reply.Dispose(); $request.content.Dispose() }
            $text = [string]$data.choices[0].message.content
            $normalized = $text.Trim() -replace '(?s)^\x60{3}(?:json)?\s*(.*?)\s*\x60{3}$','$1' -replace '\s',''
            $ok = $normalized -ceq $request.case.answer -and $data.choices[0].finish_reason -eq 'stop'
            $rows += [pscustomobject]@{name=$request.case.name; prompt=$request.case.prompt; expected=$request.case.answer
                text=$text; tokens=$data.usage.completion_tokens; finish=$data.choices[0].finish_reason; id=$data.id; correct=$ok}
            if (!$ok) { $failures += "$($request.case.name) expected $($request.case.answer), received $text" }
        }
    }
    $after = $client.GetStringAsync("$url/metrics").GetAwaiter().GetResult()
    $packed = (Get-Counter $after $packedMetric) - (Get-Counter $before $packedMetric)
    $interleaved = (Get-Counter $after $interleaveMetric) - (Get-Counter $before $interleaveMetric)
    $report = [pscustomobject]@{model=$model; thinking=[bool]$Thinking; packed_rounds=$packed; interleave_steps=$interleaved; cases=$rows}
    $report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $OutputFile -Encoding UTF8
    if ($ReferenceFile) {
        $ref = Get-Content -Raw -LiteralPath $ReferenceFile | ConvertFrom-Json
        if ($ref.model -cne $model -or [bool]$ref.thinking -ne [bool]$Thinking -or $ref.cases.Count -ne $rows.Count) {
            throw 'Reference model, thinking mode or case count differs'
        }
        $identical = 0
        for ($i=0; $i -lt $rows.Count; $i++) {
            $a,$b = $rows[$i],$ref.cases[$i]
            if ($a.name -cne $b.name -or $a.prompt -cne $b.prompt -or $a.text -cne $b.text -or $a.tokens -ne $b.tokens -or $a.finish -cne $b.finish) {
                $failures += "$($a.name) differs from the reference"
            }
            if ($TokenLog) {
                if ((Get-TokenTrace $TokenLog $a) -ceq (Get-TokenTrace $ReferenceLog $b)) { $identical++ }
                else { $failures += "$($a.name) generated different token IDs" }
            }
        }
        if ($TokenLog) { "$identical/$($rows.Count) generated token traces matched the reference" }
    }
    if ($RequireConcurrentPaths -and ($packed -eq 0 -or $interleaved -eq 0)) {
        $failures += 'The requests did not exercise both packed verification and interleaved decoding'
    }
    "$(@($rows | Where-Object correct).Count)/$($rows.Count) correct, $packed packed rounds, $interleaved interleaved decode steps"
    if ($failures.Count) { throw ($failures -join [Environment]::NewLine) }
} finally { $client.Dispose() }
