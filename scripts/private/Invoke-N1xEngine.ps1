[CmdletBinding()]
param([Parameter(Mandatory)] [string] $ModelDir, [string[]] $EngineArgs)
$ErrorActionPreference = 'Stop'
$exe = Join-Path $PSScriptRoot '..\..\target\aarch64-pc-windows-msvc\release\gb10_inference.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build the native executable with scripts\build_n1x.cmd first.' }
if (!$env:CUDA_PATH) { throw 'CUDA_PATH must point to the ARM64 CUDA toolkit.' }
$priorPath = $env:PATH
$priorCache = $env:CUDA_CACHE_PATH
$priorSize = $env:CUDA_CACHE_MAXSIZE
try {
    $env:PATH = "$(Join-Path $env:CUDA_PATH 'bin\arm64');$(Join-Path $env:CUDA_PATH 'bin');$priorPath"
    if (!$env:CUDA_CACHE_PATH) {
        $env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot '../../target/n1x-cuda-cache')).FullName
    }
    if (!$env:CUDA_CACHE_MAXSIZE) { $env:CUDA_CACHE_MAXSIZE = '2147483648' }
    & $exe --model-dir $ModelDir --no-update-check @EngineArgs
    if ($LASTEXITCODE -ne 0) { throw "Engine for $ModelDir exited with code $LASTEXITCODE" }
} finally {
    $env:PATH = $priorPath
    $env:CUDA_CACHE_PATH = $priorCache
    $env:CUDA_CACHE_MAXSIZE = $priorSize
}
