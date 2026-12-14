[CmdletBinding(DefaultParameterSetName = 'Fused')]
param(
    [ValidateSet('Auto', 'Base', 'DotH')] [string] $Model = 'Auto',
    [string] $ModelsRoot = (Join-Path $env:USERPROFILE 'models'),
    [ValidateRange(1, 65535)] [int] $Port = 9000,
    [ValidateSet('Coding','Interactive','Smoke','Benchmark','Concurrent')] [string] $Profile = 'Coding',
    [switch] $DisableMtp,
    [switch] $DumpTokens,
    [Parameter(ParameterSetName = 'Fused')] [switch] $FuseExpertGate,
    [ValidateSet('auto','ptx','cubin')] [string] $Fp4lImage = 'auto',
    [ValidateSet('Serve', 'Probe', 'Preflight')] [string] $Mode = 'Serve',
    [Parameter(ParameterSetName = 'Unfused')] [switch] $DisableExpertGateFusion,
    [switch] $DFlash2,
    [string[]] $EngineArgs = @()
)
$ErrorActionPreference = 'Stop'
$name = 'Qwen3.8-Flash-Next-FP4-Local'
$sidecar = 'mtp-doth-2.6bpw.safetensors'
$draftDir = Join-Path $ModelsRoot 'Qwen3.8-Flash-Next-DFlash2'
if ($Model -eq 'Auto') {
    $Model = if (Test-Path -LiteralPath (Join-Path $ModelsRoot "$name-DotH-MTP/$sidecar") -PathType Leaf) { 'DotH' } else { 'Base' }
    if ($Model -eq 'DotH' -and $Mode -ne 'Probe' -and !$DisableMtp -and !$PSBoundParameters.ContainsKey('DFlash2')) {
        $DFlash2 = (Test-Path -LiteralPath (Join-Path $draftDir 'config.json') -PathType Leaf) -and
                   (Test-Path -LiteralPath (Join-Path $draftDir 'model.safetensors') -PathType Leaf)
    }
}
if ($DFlash2 -and $DisableMtp) { throw 'DFlash2 requires speculation. Remove -DisableMtp to use the external draft.' }
if ($DFlash2 -and $Mode -eq 'Probe') { throw 'The FP4L GPU probe checks only the target model. Use -DFlash2 -Profile Smoke to exercise the draft.' }
if ($DFlash2 -and $Model -eq 'Base' -and !$PSBoundParameters.ContainsKey('Profile')) { $Profile = 'Smoke' }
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
    $draft = (Resolve-Path -LiteralPath $draftDir).Path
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
$params = @()
if ($Fp4lImage -ne 'auto') { $params += @('--n1x-fp4l-image',$Fp4lImage) }
if ($FuseExpertGate) { $params += @('--n1x-fuse-expert-gate','on') }
elseif ($DisableExpertGateFusion -or $PSBoundParameters.ContainsKey('FuseExpertGate')) { $params += @('--n1x-fuse-expert-gate','off') }
if ($Mode -eq 'Probe') {
    $params += '--probe-fp4l-gpu'
} else {
    $params += @('--server','--host','127.0.0.1','--port',"$Port",'--ple-ram','ssd','--gpu-wait','block')
    if ($Profile -in 'Coding','Interactive','Concurrent') {
        $interactive = $Profile -eq 'Interactive'
        $coding = $Profile -in 'Coding','Interactive'
        $context = if ($coding) { '262144' } else { '65536' }
        $packLanes = if ($Model -eq 'DotH' -and !$DisableMtp) { 'on' } else { 'off' }
        # The chat API uses the remaining context when the client omits its output budget.
        if (!($EngineArgs -match '^--max-seq-len(=|$)')) { $params += @('--max-seq-len',$context) }
        $lanes = if ($coding) { '8' } else { '4' }
        if (!($EngineArgs -match '^--max-batch(=|$)')) { $params += @('--max-batch',$lanes) }
        if (!($EngineArgs -match '^--lane-pack(=|$)')) { $params += @('--lane-pack',$packLanes) }
        if ($coding) {
            if (!($EngineArgs -match '^--kv-pool(=|$)')) { $params += @('--kv-pool','lazy') }
            if (!($EngineArgs -match '^--kv-pool-gb(=|$)')) { $params += @('--kv-pool-gb','8') }
            if (!($EngineArgs -match '^--kv-pool-reserve-pct(=|$)')) { $params += @('--kv-pool-reserve-pct','15') }
        }
        $params += @('--prefix-ckpt-mem-gb','0','--graph-precapture','on')
        $chunk = if ($interactive) { '4096' } else { '1024' }
        if (!($EngineArgs -match '^--prefill-chunk(=|$)')) { $params += @('--prefill-chunk',$chunk) }
        if ($interactive -and !($EngineArgs -match '^--chunked-prefill(=|$)')) { $params += @('--chunked-prefill','cap2048') }
        if ($interactive -and $DFlash2 -and !($EngineArgs -match '^--df2-k(=|$)')) { $params += @('--df2-k','3') }
        if (!($EngineArgs -match '^--prefill-interleave(=|$)')) { $params += @('--prefill-interleave','2') }
        if (!($EngineArgs -match '^--prefix-cache(=|$)')) {
            $cache = if ($interactive) { 'on' } else { 'off' }
            $params += @('--prefix-cache',$cache)
        }
        if ($coding -and !($EngineArgs -match '^--prefix-pool-gb(=|$)')) {
            $params += @('--prefix-pool-gb','0')
        }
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
& "$PSScriptRoot/private/Invoke-N1xEngine.ps1" -ModelDir $pack -EngineArgs ($params + $EngineArgs)
