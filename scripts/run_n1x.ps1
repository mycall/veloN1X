[CmdletBinding(DefaultParameterSetName = 'Fused')]
param(
    [ValidateSet('Auto', 'Base', 'DotH')] [string] $Model = 'Auto',
    [string] $ModelsRoot = (Join-Path $env:USERPROFILE 'models'),
    [ValidateRange(1, 65535)] [int] $Port = 9000,
    [ValidateSet('Smoke','Benchmark','Concurrent')] [string] $Profile = 'Concurrent',
    [switch] $DisableMtp,
    [switch] $DumpTokens,
    [Parameter(ParameterSetName = 'Fused')] [switch] $FuseExpertGate,
    [ValidateSet('auto','ptx','cubin')] [string] $Fp4lImage = 'auto',
    [ValidateSet('Serve', 'Probe', 'Preflight')] [string] $Mode = 'Serve',
    [Parameter(ParameterSetName = 'Unfused')] [switch] $DisableExpertGateFusion,
    [switch] $DFlash2
)
$ErrorActionPreference = 'Stop'
$name = 'Qwen3.8-Flash-Next-FP4-Local'
$sidecar = 'mtp-doth-2.6bpw.safetensors'
if ($Model -eq 'Auto') {
    $Model = if (Test-Path -LiteralPath (Join-Path $ModelsRoot "$name-DotH-MTP/$sidecar") -PathType Leaf) { 'DotH' } else { 'Base' }
}
if ($DFlash2 -and $DisableMtp) { throw 'DFlash2 requires speculation. Remove -DisableMtp to use the external draft.' }
if ($DFlash2 -and $Mode -eq 'Probe') { throw 'The FP4L GPU probe checks only the target model. Use -DFlash2 -Profile Smoke to exercise the draft.' }
if ($DFlash2 -and !$PSBoundParameters.ContainsKey('Profile')) { $Profile = 'Smoke' }
if ($Model -eq 'DotH') { $name += '-DotH-MTP' }
$pack = (Resolve-Path -LiteralPath (Join-Path $ModelsRoot $name)).Path
foreach ($file in 'config.json','tokenizer.json','chat_template.jinja','model.safetensors.index.json') {
    if (!(Test-Path -LiteralPath (Join-Path $pack $file) -PathType Leaf)) { throw "Missing $file in $pack" }
}
$sidecarBytes = 0L
if ($Model -eq 'DotH') {
    $sidecarBytes = (Get-Item -LiteralPath (Join-Path $pack $sidecar)).Length
}
if ($DFlash2) {
    $draft = (Resolve-Path -LiteralPath (Join-Path $ModelsRoot 'Qwen3.8-Flash-Next-DFlash2')).Path
    foreach ($file in 'config.json','model.safetensors') {
        if (!(Test-Path -LiteralPath (Join-Path $draft $file) -PathType Leaf)) { throw "Missing $file in $draft" }
    }
    $sidecarBytes += (Get-Item -LiteralPath (Join-Path $draft 'model.safetensors')).Length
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
    Write-Host ('{0}: {1} indexed shards, {2:N3} GiB on disk including selected draft files' -f $name,$shards.Count,($bytes / 1GB))
    return
}
$exe = Join-Path $PSScriptRoot '..\target\aarch64-pc-windows-msvc\release\gb10_inference.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build the native executable with scripts\build_n1x.cmd first.' }
if (!$env:CUDA_PATH) { throw 'CUDA_PATH must point to the ARM64 CUDA toolkit.' }
$priorPath = $env:PATH
$priorCache = $env:CUDA_CACHE_PATH
$priorSize = $env:CUDA_CACHE_MAXSIZE
try {
    $env:PATH = "$(Join-Path $env:CUDA_PATH 'bin\arm64');$(Join-Path $env:CUDA_PATH 'bin');$priorPath"
    if (!$env:CUDA_CACHE_PATH) {
        $env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot '../target/n1x-cuda-cache')).FullName
    }
    if (!$env:CUDA_CACHE_MAXSIZE) { $env:CUDA_CACHE_MAXSIZE = '2147483648' }
    $params = @('--model-dir',$pack,'--no-update-check')
    if ($Fp4lImage -ne 'auto') { $params += @('--n1x-fp4l-image',$Fp4lImage) }
    if ($FuseExpertGate) { $params += @('--n1x-fuse-expert-gate','on') }
    elseif ($DisableExpertGateFusion -or $PSBoundParameters.ContainsKey('FuseExpertGate')) { $params += @('--n1x-fuse-expert-gate','off') }
    if ($Mode -eq 'Probe') {
        $params += '--probe-fp4l-gpu'
    } else {
        $params += @('--server','--host','127.0.0.1','--port',"$Port",'--ple-ram','ssd','--gpu-wait','block')
        if ($Profile -eq 'Concurrent') {
            $packLanes = if ($Model -eq 'DotH' -and !$DisableMtp) { 'on' } else { 'off' }
            $params += @('--max-batch','4','--max-seq-len','65536','--max-tokens','512','--prefix-cache','off',
                '--prefix-ckpt-mem-gb','0','--graph-precapture','on','--lane-pack',$packLanes,
                '--prefill-chunk','1024','--prefill-interleave','2')
        } elseif ($Profile -eq 'Benchmark') {
            $params += @('--max-batch','3','--max-seq-len','65536','--max-tokens','512','--prefix-cache','on')
        } else {
            $params += @('--max-batch','1','--max-seq-len','4096','--max-tokens','128','--prefix-cache','off',
                '--prefix-ckpt-mem-gb','0','--graph-precapture','off')
        }
        if ($DumpTokens) { $params += '--dump-tokens' }
        if ($DFlash2) { $params += @('--spec-source','dflash2','--draft-dir',$draft) }
        if ($DisableMtp -or ($Model -eq 'Base' -and !$DFlash2)) { $params += @('--mtp','off') }
        $sidecarMode = if ($Model -eq 'DotH' -and !$DisableMtp) { 'auto' } else { 'off' }
        $params += @('--fp4l-mtp-sidecar',$sidecarMode)
    }
    & $exe @params
    if ($LASTEXITCODE -ne 0) { throw "$name engine exited with code $LASTEXITCODE" }
} finally {
    $env:PATH = $priorPath
    $env:CUDA_CACHE_PATH = $priorCache
    $env:CUDA_CACHE_MAXSIZE = $priorSize
}
