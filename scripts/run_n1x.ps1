[CmdletBinding()]
param(
    [ValidateSet('Base', 'DotH')] [string] $Model = 'Base',
    [string] $ModelsRoot = (Join-Path $env:USERPROFILE 'models'),
    [ValidateRange(1, 65535)] [int] $Port = 9000,
    [ValidateSet('Serve', 'Probe', 'Preflight')] [string] $Mode = 'Serve'
)
$ErrorActionPreference = 'Stop'
$name = 'Qwen3.8-Flash-Next-FP4-Local'
if ($Model -eq 'DotH') { $name += '-DotH-MTP' }
$pack = (Resolve-Path -LiteralPath (Join-Path $ModelsRoot $name)).Path
foreach ($file in 'config.json','tokenizer.json','chat_template.jinja','model.safetensors.index.json') {
    if (!(Test-Path -LiteralPath (Join-Path $pack $file) -PathType Leaf)) { throw "Missing $file in $pack" }
}
$sidecarBytes = 0L
if ($Model -eq 'DotH') {
    $sidecarBytes = (Get-Item -LiteralPath (Join-Path $pack 'mtp-doth-2.6bpw.safetensors')).Length
}
if ($Mode -eq 'Preflight') {
    # The index is large. Parse it once and keep only the distinct relative shard paths.
    $index = [IO.File]::ReadAllText((Join-Path $pack 'model.safetensors.index.json')) | ConvertFrom-Json
    $shards = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($entry in $index.weight_map.PSObject.Properties) { [void]$shards.Add($entry.Value) }
    if (!$shards.Count) { throw "Empty weight map in $pack" }
    $bytes = $sidecarBytes
    foreach ($shard in $shards) {
        $bytes += (Get-Item -LiteralPath (Join-Path $pack $shard)).Length
    }
    Write-Host ('{0}: {1} indexed shards, {2:N3} GiB on disk including any selected sidecar' -f $name,$shards.Count,($bytes / 1GB))
    return
}
$exe = Join-Path $PSScriptRoot '..\target\aarch64-pc-windows-msvc\release\gb10_inference.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build the native executable with scripts\build_n1x.cmd first.' }
if (!$env:CUDA_PATH) { throw 'CUDA_PATH must point to the ARM64 CUDA toolkit.' }
$priorPath = $env:PATH
try {
    $env:PATH = "$(Join-Path $env:CUDA_PATH 'bin\arm64');$(Join-Path $env:CUDA_PATH 'bin');$priorPath"
    $params = @('--model-dir',$pack,'--no-update-check')
    if ($Mode -eq 'Probe') {
        $params += '--probe-fp4l-gpu'
    } else {
        $params += @('--server','--host','127.0.0.1','--port',"$Port",'--max-batch','1','--max-seq-len','4096',
            '--max-tokens','128','--prefix-cache','off','--prefix-ckpt-mem-gb','0','--ple-ram','ssd',
            '--graph-precapture','off','--gpu-wait','block')
        if ($Model -eq 'Base') { $params += @('--mtp','off','--fp4l-mtp-sidecar','off') }
        else { $params += @('--fp4l-mtp-sidecar','auto') }
    }
    & $exe @params
    if ($LASTEXITCODE -ne 0) { throw "$name engine exited with code $LASTEXITCODE" }
} finally { $env:PATH = $priorPath }
