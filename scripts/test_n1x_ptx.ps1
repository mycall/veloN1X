[CmdletBinding()]
param([Parameter(Mandatory)] [string] $PtxDir)
$ErrorActionPreference = 'Stop'
$reference = Join-Path $PSScriptRoot '..\src\ptx'
function Get-Signatures([string] $Path) {
    $entries = [Collections.Generic.Dictionary[string,string]]::new([StringComparer]::Ordinal)
    $source = [IO.File]::ReadAllText($Path)
    foreach ($match in [regex]::Matches($source, '(?s)\.entry\s+(\w+)\s*\((.*?)\)')) {
        $params = ($match.Groups[2].Value -replace '\b\w+_param_\d+\b','ARG' -replace '\s+',' ').Trim()
        $entries.Add($match.Groups[1].Value, $params)
    }
    if (!$entries.Count) { throw "No PTX entries in $Path" }
    return ,$entries
}
# The tracked per-module build receipts exclude legacy probe PTX outside the engine manifest.
$modules = @(Get-ChildItem -LiteralPath $reference -Filter '*.ptx.meta.ptx' -File | ForEach-Object {
    Get-Item -LiteralPath ($_.FullName.Substring(0, $_.FullName.Length - '.meta.ptx'.Length))
})
if (!$modules.Count) { throw "Missing Linux reference modules in $reference" }
$ptr = '.param .u64 .ptr .align 1 ARG'
$int32 = '.param .u32 ARG'
# The native FP4L additions have no entry in the upstream PTX. Check their ABI
# with the same strict comparison as the shared entries, including pointer width.
$nativeRoutes = @{
    xf_route_rank    = (@($ptr) * 3 + @($int32) * 2) -join ', '
    xf_route_offsets = (@($ptr) * 5 + @($int32) * 3) -join ', '
    xf_route_scatter = (@($ptr) * 6 + @($int32) * 3) -join ', '
}
$count = 0
foreach ($module in $modules) {
    $expected = Get-Signatures $module.FullName
    if ($module.Name -ceq 'gpu_fp4l.ptx') {
        foreach ($name in $nativeRoutes.Keys) {
            if ($expected.ContainsKey($name) -and $expected[$name] -cne $nativeRoutes[$name]) {
                throw "Reference ABI conflicts with native $name"
            }
            $expected[$name] = $nativeRoutes[$name]
        }
    }
    $windows = Get-Signatures (Join-Path $PtxDir $module.Name)
    if ($expected.Count -ne $windows.Count) { throw "$($module.Name) entry count differs" }
    foreach ($name in $expected.Keys) {
        if (!$windows.ContainsKey($name) -or $windows[$name] -cne $expected[$name]) {
            throw "$($module.Name) entry $name has different parameters"
        }
    }
    $count += $windows.Count
}
Write-Output "Matched $count PTX entry signatures across $($modules.Count) modules."
