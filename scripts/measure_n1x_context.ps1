#requires -Version 7.0
[CmdletBinding()]
param(
    [ValidateSet(1,2,4,8)][int[]]$Clients = @(1,2,4,8),
    [string]$ModelDir = (Join-Path $env:USERPROFILE 'models/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP'),
    [ValidateRange(1,65535)][int]$Port = 9123,
    [Parameter(Mandatory)][string]$OutputDirectory
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$exe=(Get-Item "$root/target/aarch64-pc-windows-msvc/release/gb10_inference.exe").FullName
$pack=(Get-Item -LiteralPath $ModelDir).FullName
$out=(New-Item -ItemType Directory -Force $OutputDirectory).FullName
$trained=(Get-Content -Raw -LiteralPath "$pack/config.json" | ConvertFrom-Json).text_config.max_position_embeddings
if (!$trained -or $trained -gt 262144) { throw 'Expected a Qwen3.8 Flash-Next pack with a supported trained window' }
$listeners=[Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
if ($listeners.Port -contains $Port) { throw "Port $Port is occupied" }
$manifest=Join-Path $out 'manifest.json'
if (Get-ChildItem -LiteralPath $out -Force | Select-Object -First 1) { throw "Output directory is not empty: $out" }
$binary=[IO.File]::OpenRead($exe)
$sha=[Security.Cryptography.SHA256]::Create()
try { $digest=[BitConverter]::ToString($sha.ComputeHash($binary)).Replace('-','').ToLowerInvariant() }
finally { $sha.Dispose(); $binary.Dispose() }
[ordered]@{
    started_utc=[DateTime]::UtcNow.ToString('o')
    windows_build=[Environment]::OSVersion.Version.ToString()
    executable_sha256=$digest
    model_directory=(Split-Path -Leaf $pack)
    trained_context=$trained
    clients=$Clients
} | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath $manifest
$unserved=@()
foreach ($width in $Clients) {
    for ($ctx=$trained; $ctx -ge 4096; $ctx-=4096) {
        $dir=Join-Path $out "c$width-$ctx"
        if (Test-Path -LiteralPath $dir) { throw "Output already exists: $dir" }
        [void](New-Item -ItemType Directory $dir)
        $start=[Diagnostics.ProcessStartInfo]::new($exe)
        $start.UseShellExecute=$false
        $start.CreateNoWindow=$true
        $start.WorkingDirectory=$root
        $start.RedirectStandardOutput=$true
        $start.RedirectStandardError=$true
        $start.Environment['PATH']="$env:CUDA_PATH\bin\arm64;$env:CUDA_PATH\bin;$env:PATH"
        if (!$env:CUDA_CACHE_PATH) { $start.Environment['CUDA_CACHE_PATH']=(New-Item -ItemType Directory -Force "$root/target/n1x-cuda-cache").FullName }
        if (!$env:CUDA_CACHE_MAXSIZE) { $start.Environment['CUDA_CACHE_MAXSIZE']='2147483648' }
        foreach ($arg in @('--model-dir',$pack,'--server','--host','127.0.0.1','--port',$Port,
                '--max-batch',$width,'--max-seq-len',$ctx,'--max-tokens','128','--prefix-cache','off',
                '--prefix-ckpt-mem-gb','0','--ple-ram','ssd','--gpu-wait','block','--fp4l-mtp-sidecar','auto',
                '--graph-precapture','off','--no-update-check')) { $start.ArgumentList.Add([string]$arg) }
        $p=[Diagnostics.Process]::Start($start)
        $p.Id | Set-Content "$dir/pid"
        $stdout=[IO.FileStream]::new("$dir/server.out",'CreateNew','Write','ReadWrite',1)
        $stderr=[IO.FileStream]::new("$dir/server.err",'CreateNew','Write','ReadWrite',1)
        try {
            $copyOut=$p.StandardOutput.BaseStream.CopyToAsync($stdout)
            $copyErr=$p.StandardError.BaseStream.CopyToAsync($stderr)
            $until=[DateTime]::UtcNow.AddMinutes(10)
            $ready=$false
            $servingPattern="^SERVING .*ctx=$ctx batch=$width .*spec=mtp "
            while (!$p.HasExited -and [DateTime]::UtcNow -lt $until) {
                if (Select-String -LiteralPath "$dir/server.out" -Pattern '^SERVING ' -Quiet) {
                    if (!(Select-String -LiteralPath "$dir/server.out" -Pattern $servingPattern -Quiet)) {
                        throw "Effective server configuration differs ($dir)"
                    }
                    try { $ready=(Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok' }
                    catch { $ready=$false }
                    if ($ready) { break }
                }
                Start-Sleep -Milliseconds 350
            }
            if (!$ready) {
                if (!$p.HasExited) { throw "Server startup timed out ($dir)" }
                [void]$copyErr.GetAwaiter().GetResult()
                $stderr.Flush()
                $errText=Get-Content -Raw "$dir/server.err"
                if ($errText -notmatch 'FP4-Local (requires .* including reserve|needs .* host headroom including reserve)') { throw "Server failed outside memory admission ($dir): $errText" }
                [pscustomobject]@{clients=$width;context=$ctx;result='refused'} | Export-Csv -Append "$out/admission.csv"
                continue
            }
            Write-Host "Measuring $width clients at $ctx tokens per lane"
            & "$PSScriptRoot/bench_n1x.ps1" -Suite ContextLimit -Clients $width -ContextTokens $ctx -Port $Port -OutputDirectory "$dir/requests"
        } finally {
            if (!$p.HasExited) { $p.Kill(); $p.WaitForExit() }
            foreach ($copy in @($copyOut,$copyErr)) { if ($copy) { [void]$copy.GetAwaiter().GetResult() } }
            $stdout.Dispose(); $stderr.Dispose(); $p.Dispose()
        }
        if (!(Select-String -LiteralPath "$dir/server.out" -Pattern "^SERVING .*ctx=$ctx batch=$width .*spec=mtp " -Quiet)) {
            throw "Effective context, lane count or MTP mode differed from the requested settings ($dir)"
        }
        [pscustomobject]@{clients=$width;context=$ctx;result='served'} | Export-Csv -Append "$out/admission.csv"
        break
    }
    if ($ctx -lt 4096) { $unserved+=$width }
}
if ($unserved.Count) { throw "No context of at least 4096 tokens admitted at client counts: $($unserved -join ', '). See admission.csv." }
