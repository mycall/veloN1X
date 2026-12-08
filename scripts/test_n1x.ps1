[CmdletBinding()]
param(
    [string] $ModelDir = (Join-Path $env:USERPROFILE 'models\Qwen3.8-Flash-Next-FP4-Local'),
    [switch] $SkipBuild
)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (!$SkipBuild) {
        & "$PSScriptRoot\build_n1x.cmd"
        if ($LASTEXITCODE) { throw "Native build failed ($LASTEXITCODE)" }
    }
    $release = 'target/aarch64-pc-windows-msvc/release'
    $exe = (Get-Item "$release/gb10_inference.exe").FullName
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($exe))
    try {
        [void]$reader.BaseStream.Seek(0x3c, 'Begin')
        $pe = $reader.ReadInt32()
        [void]$reader.BaseStream.Seek($pe, 'Begin')
        if ($reader.ReadUInt32() -ne 0x4550 -or $reader.ReadUInt16() -ne 0xaa64) { throw 'Expected an ARM64 PE executable' }
    } finally { $reader.Dispose() }
    $ptx = Get-ChildItem "$release/build" -Recurse -Filter gpu_fp4l.ptx | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if (!$ptx) { throw 'Build the native PTX first' }
    & "$PSScriptRoot/test_n1x_ptx.ps1" -PtxDir $ptx.DirectoryName
    $anyhow = Get-ChildItem $release -Recurse -Filter 'libanyhow*.rlib' | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if (!$anyhow) { throw 'Missing native anyhow library' }
    $shard = Get-ChildItem -LiteralPath $ModelDir -File -Recurse -Filter '*.safetensors' | Where-Object Length -ge (4GB+4096) | Select-Object -First 1
    if (!$shard) { throw "Expected a shard over 4 GiB in $ModelDir" }
    foreach ($case in 'budget_cases','position_check') {
        $output = "target/n1x_$case.exe"
        & rustc --edition=2021 --target aarch64-pc-windows-msvc --extern "anyhow=$($anyhow.FullName)" "tests/n1x/$case.rs" -o $output
        if ($LASTEXITCODE) { throw "Could not compile $case" }
        & $output $shard.FullName
        if ($LASTEXITCODE) { throw "$case failed" }
    }
} finally { Pop-Location }
