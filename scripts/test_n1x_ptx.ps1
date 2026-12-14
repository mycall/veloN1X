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
$nativeEntries = @{
    xf_router_prefill_512 = (@($ptr) * 3) -join ', '
    xf_router_topk_route = (@($ptr) * 8 + @($int32)) -join ', '
    xf_sg_scalar     = (@($ptr) * 3 + @($int32) * 2) -join ', '
    xf_sg_combine    = (@($ptr) * 7 + @($int32) * 3) -join ', '
    xf_route_rank    = (@($ptr) * 3 + @($int32) * 2) -join ', '
    xf_route_offsets = (@($ptr) * 5 + @($int32) * 3) -join ', '
    xf_route_scatter = (@($ptr) * 6 + @($int32) * 3) -join ', '
    xf_mx8_fixup48   = (@('.param .align 8 .b8 ARG[80]', $ptr) + @($int32) * 3) -join ', '
    xf_nv4_gu_silu   = (@($ptr) * 10 + @($int32) * 2) -join ', '
    xf_nv4_gu_silu_tc = (@($ptr) * 10 + @($int32) * 2) -join ', '
    xf_nv4_down_tc = (@($ptr) * 10 + @($int32) * 2) -join ', '
    xf_nv4_decode_gu_silu = (@($ptr) * 7 + @($int32) * 3) -join ', '
    xf_nv4_decode_gu_mask = (@($ptr) * 7 + @($int32) * 3 + @($ptr) * 2) -join ', '
    xf_nv4_down_mask = (@($ptr) * 8 + @($int32) * 3) -join ', '
    xf_nv4_down_single = (@($ptr) * 7) -join ', '
}
$count = 0
foreach ($module in $modules) {
    $expected = Get-Signatures $module.FullName
    if ($module.Name -ceq 'gpu_fp4l.ptx') {
        foreach ($name in $nativeEntries.Keys) {
            if ($expected.ContainsKey($name) -and $expected[$name] -cne $nativeEntries[$name]) {
                throw "Reference ABI conflicts with native $name"
            }
            $expected[$name] = $nativeEntries[$name]
        }
    }
    if ($module.Name -ceq 'exl3_bench.ptx') {
        $expected['xq_qsa_dense_key_append'] = (@($ptr) * 4 + @($int32) * 4) -join ', '
        $expected['xq_attn_sel_pq8_n1x'] = $expected['xq_attn_sel_pq8']
        $expected['xq_gather_prime_n1x'] = (@($ptr) * 6 + @('.param .align 4 .b8 ARG[256]', '.param .u64 ARG') + @($int32) * 4) -join ', '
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
