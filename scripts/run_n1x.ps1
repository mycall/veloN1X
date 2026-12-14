[CmdletBinding(DefaultParameterSetName = 'Named')]
param(
    [Parameter(ParameterSetName = 'Named', Position = 0)]
    [ValidateNotNullOrEmpty()] [string] $Model = 'Auto',
    [Parameter(ParameterSetName = 'Directory', Mandatory)]
    [ValidateNotNullOrEmpty()] [string] $ModelDir,
    [string] $ModelsRoot = (Join-Path $env:USERPROFILE 'models'),
    [ValidateRange(1, 65535)] [int] $Port = 9000,
    [Parameter(ParameterSetName = 'Named')] [ValidateSet('Coding','Interactive','Smoke','Benchmark','Concurrent')] [string] $Profile,
    [Parameter(ParameterSetName = 'Named')] [switch] $DisableMtp,
    [Parameter(ParameterSetName = 'Named')] [switch] $DumpTokens,
    [Parameter(ParameterSetName = 'Named')] [switch] $FuseExpertGate,
    [Parameter(ParameterSetName = 'Named')] [ValidateSet('auto','ptx','cubin')] [string] $Fp4lImage,
    [Parameter(ParameterSetName = 'Named')] [ValidateSet('Serve','Probe','Preflight')] [string] $Mode,
    [Parameter(ParameterSetName = 'Named')] [switch] $DisableExpertGateFusion,
    [Parameter(ParameterSetName = 'Named')] [switch] $DFlash2,
    [string[]] $EngineArgs = @()
)
$ErrorActionPreference = 'Stop'

if ($PSCmdlet.ParameterSetName -eq 'Named') {
    if ($Model -in 'Auto','Base','DotH') {
        $PSBoundParameters['Model'] = $Model
        & "$PSScriptRoot/run_qwen38fn.ps1" @PSBoundParameters
        return
    }
    foreach ($option in 'Profile','DisableMtp','DumpTokens','FuseExpertGate','Fp4lImage','Mode','DisableExpertGateFusion','DFlash2') {
        if ($PSBoundParameters.ContainsKey($option)) { throw "-$option is a Qwen preset option. Pass native options for $Model with -EngineArgs." }
    }
    $ModelDir = Join-Path $ModelsRoot $Model
}

$pack = Get-Item -LiteralPath $ModelDir
if (!$pack.PSIsContainer) { throw "Expected a model directory at $ModelDir" }
$serveArgs = @('--server','--host','127.0.0.1','--port',"$Port") + $EngineArgs
& "$PSScriptRoot/private/Invoke-N1xEngine.ps1" -ModelDir $pack.FullName -EngineArgs $serveArgs
