[CmdletBinding()]
param(
    [string] $ModelDir = (Join-Path $env:USERPROFILE 'models\Qwen3.8-Flash-Next-FP4-Local'),
    [switch] $SkipBuild,
    [switch] $StageRuntime,
    [switch] $Cubin
)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (!$SkipBuild) {
        if ($Cubin) { & "$PSScriptRoot\build_n1x.cmd" build cubin }
        else { & "$PSScriptRoot\build_n1x.cmd" }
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
    # Feature and check builds can leave several PTX directories under release/build.
    # Cargo's depfile identifies the one actually embedded in this executable.
    $depfile = (Get-Item "$release/gb10_inference.d").FullName
    $inputs = ' ' + [IO.File]::ReadAllText($depfile).Replace('\ ',' ').Replace("`r",' ').Replace("`n",' ') + ' '
    $ptx = @(Get-ChildItem "$release/build" -Recurse -Filter gpu_fp4l.ptx | Where-Object {
        $inputs.Contains(' ' + $_.FullName + ' ')
    })
    if ($ptx.Count -ne 1) { throw "Expected one embedded FP4L PTX in $depfile, found $($ptx.Count)" }
    & "$PSScriptRoot/test_n1x_ptx.ps1" -PtxDir $ptx[0].DirectoryName
    $anyhow = Get-ChildItem $release -Recurse -Filter 'libanyhow*.rlib' | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if (!$anyhow) { throw 'Missing native anyhow library' }
    $shard = Get-ChildItem -LiteralPath $ModelDir -File -Recurse -Filter '*.safetensors' | Where-Object Length -ge (4GB+4096) | Select-Object -First 1
    if (!$shard) { throw "Expected a shard over 4 GiB in $ModelDir" }
    # Exercise the AArch64 NEON implementation and its scalar tails in the real module.
    & rustc --edition=2021 --target aarch64-pc-windows-msvc --test --extern "anyhow=$($anyhow.FullName)" tests/n1x/bf12.rs -o target/n1x_bf12_tests.exe
    if ($LASTEXITCODE) { throw 'Could not compile native BF12 tests' }
    & target/n1x_bf12_tests.exe
    if ($LASTEXITCODE) { throw 'Native BF12 tests failed' }
    # The release's half crate carries transitive dependencies. Cargo versions
    # use either a shared deps directory or separate per-crate output directories.
    $rlibs = @(Get-ChildItem -LiteralPath $release -Recurse -Filter '*.rlib')
    $half = $rlibs | Where-Object Name -Like 'libhalf-*.rlib' | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if (!$half) { throw 'Missing native half library' }
    $searchDirs = @($rlibs.DirectoryName)
    $searchDirs += @(Get-ChildItem -LiteralPath target/release -Recurse -Filter '*.dll' | Select-Object -ExpandProperty DirectoryName)
    $flags = @('--edition=2021','--target','aarch64-pc-windows-msvc','--test','-O','--extern',"half=$($half.FullName)")
    $flags += @($searchDirs | Sort-Object -Unique | ForEach-Object { "-Ldependency=$_" })
    $flags += @('src/fp4l/codec.rs','-o','target/n1x_ple_codec_tests.exe')
    $argFile = Join-Path (Resolve-Path $release).Path 'n1x_ple_codec_args.txt'
    [IO.File]::WriteAllLines($argFile, [string[]]$flags, [Text.UTF8Encoding]::new($false))
    & rustc "@$argFile"
    if ($LASTEXITCODE) { throw 'Could not compile the native FP4-Local PLE test' }
    & target/n1x_ple_codec_tests.exe
    if ($LASTEXITCODE) { throw 'FP4-Local PLE lookup and scalar decoder disagree' }
    & rustc --edition=2021 --target aarch64-pc-windows-msvc --test -O src/exl3_forward/ple/row_reuse.rs -o target/n1x_ple_row_reuse_tests.exe
    if ($LASTEXITCODE) { throw 'Could not compile the native PLE row reuse test' }
    & target/n1x_ple_row_reuse_tests.exe
    if ($LASTEXITCODE) { throw 'FP4-Local PLE row reuse changed the decoded rows' }
    & rustc --edition=2021 --target aarch64-pc-windows-msvc --test -O src/exl3_forward/ple/read_ahead.rs -o target/n1x_ple_read_ahead_tests.exe
    if ($LASTEXITCODE) { throw 'Could not compile the native PLE read-ahead test' }
    & target/n1x_ple_read_ahead_tests.exe
    if ($LASTEXITCODE) { throw 'PLE read-ahead changed the requested histories' }
    & rustc --edition=2021 --target aarch64-pc-windows-msvc --test -O src/exl3_forward/ple/ahead.rs -o target/n1x_ple_ahead_tests.exe
    if ($LASTEXITCODE) { throw 'Could not compile the PLE preparation tests' }
    & target/n1x_ple_ahead_tests.exe
    if ($LASTEXITCODE) { throw 'PLE preparation handoff or cancellation failed' }
    $oldManifest = $env:CARGO_MANIFEST_DIR
    try {
        $env:CARGO_MANIFEST_DIR = (Get-Location).Path
        & rustc --edition=2021 --target aarch64-pc-windows-msvc --test tests/n1x/lane_pack_wiring.rs -o target/n1x_lane_pack_wiring.exe
        if ($LASTEXITCODE) { throw 'Could not compile the native lane-pack wiring tests' }
        & target/n1x_lane_pack_wiring.exe
        if ($LASTEXITCODE) { throw 'Native lane-pack wiring checks failed' }
    } finally { $env:CARGO_MANIFEST_DIR = $oldManifest }
    foreach ($case in 'budget_cases','position_check') {
        $output = "target/n1x_$case.exe"
        & rustc --edition=2021 --target aarch64-pc-windows-msvc --extern "anyhow=$($anyhow.FullName)" "tests/n1x/$case.rs" -o $output
        if ($LASTEXITCODE) { throw "Could not compile $case" }
        & $output $shard.FullName
        if ($LASTEXITCODE) { throw "$case failed" }
    }
    if ($StageRuntime) {
        $driverTests = Join-Path (Resolve-Path target).Path 'n1x-driver-checks'
        & "$PSScriptRoot/../tests/n1x/driver_checks.cmd" $ptx[0].DirectoryName $driverTests
        if ($LASTEXITCODE) { throw 'Native CUDA indexer or plain decode staging checks failed' }
        $pack=(Resolve-Path -LiteralPath $ModelDir).Path
        $stage=(New-Item -ItemType Directory -Force ("target/N1X runtime " + [char]0x03a9)).FullName
        $image=Join-Path $stage 'gb10_inference.exe'
        Copy-Item -LiteralPath $exe -Destination $image -Force
        $previousPath=$env:PATH
        Push-Location -LiteralPath $stage
        try {
            $env:PATH="$env:CUDA_PATH\bin\arm64;$env:CUDA_PATH\bin;$env:SystemRoot\System32;$env:SystemRoot"
            & $image --version
            if ($LASTEXITCODE) { throw 'The staged executable failed to start' }
            $modes = if ($Cubin) { 'cubin','ptx' } else { 'auto' }
            foreach ($mode in $modes) {
                & $image --model-dir $pack --probe-fp4l-gpu --no-update-check --n1x-fp4l-image $mode
                if ($LASTEXITCODE) { throw "The staged model probe failed for FP4L image $mode" }
            }
        } finally { $env:PATH=$previousPath; Pop-Location }
    }
} finally { Pop-Location }
