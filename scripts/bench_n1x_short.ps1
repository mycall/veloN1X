# December 8 coding workload. Use a fresh server for cold results and keep
# repeated waves separate when prompt caching is on. Includes request setup,
# queueing and prefill. The 96-token cap checks throughput, not code quality.
param(
    [ValidateRange(1,65535)] [int] $Port = 9000,
    [ValidateRange(1,8)] [int[]] $Waves = @(1,2,4,8),
    [ValidateRange(1,4096)] [int] $Rows = 40,
    [ValidateRange(1,4096)] [int] $OutputTokens = 96
)
$ErrorActionPreference = 'Stop'
$url = "http://127.0.0.1:$Port"
$model = (Invoke-RestMethod "$url/v1/models").data[0].id
$http = [Net.Http.HttpClient]::new()
$http.Timeout = [TimeSpan]::FromMinutes(6)
try {
    foreach ($c in $Waves) {
        $pending = @()
        $clock = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt $c; $i++) {
            $prompt = "Review module $c/$i. " + ("fn value(x: usize) -> usize { x + 1 } // sample`n" * $Rows) +
                      " Write a complete Rust implementation of an LRU cache with comments."
            $payload = @{
                model = $model
                messages = @(@{role='user'; content=$prompt})
                temperature = 0
                max_tokens = $OutputTokens
                chat_template_kwargs = @{enable_thinking=$false}
            }
            $json = $payload | ConvertTo-Json -Compress -Depth 6
            $body = [Net.Http.StringContent]::new($json, [Text.Encoding]::UTF8, 'application/json')
            $pending += $http.PostAsync("$url/v1/chat/completions", $body)
        }
        $tokens = 0
        $cached = 0
        foreach ($task in $pending) {
            $response = $task.GetAwaiter().GetResult()
            try {
                $raw = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
                if (!$response.IsSuccessStatusCode) { throw $raw }
                $r = $raw | ConvertFrom-Json
                if (!$r.choices[0].message.content -or $r.choices[0].finish_reason -notin 'length','stop') { throw $raw }
                $tokens += $r.usage.completion_tokens
                $cached += [int]$r.usage.prompt_tokens_details.cached_tokens
                "  prompt=$($r.usage.prompt_tokens) output=$($r.usage.completion_tokens) gen_tps=$([math]::Round($r.timings.predicted_per_second,2))"
            } finally { $response.Dispose() }
        }
        $clock.Stop()
        $rate = [math]::Round($tokens / $clock.Elapsed.TotalSeconds, 2)
        "C$c rows=$Rows wall=$([math]::Round($clock.Elapsed.TotalSeconds,2)) output_tps=$rate cached_tokens=$cached"
    }
} finally { $http.Dispose() }
