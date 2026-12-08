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
$count = 0
foreach ($module in $modules) {
    $linux = Get-Signatures $module.FullName
    $windows = Get-Signatures (Join-Path $PtxDir $module.Name)
    if ($linux.Count -ne $windows.Count) { throw "$($module.Name) entry count differs" }
    foreach ($name in $linux.Keys) {
        if (!$windows.ContainsKey($name) -or $windows[$name] -cne $linux[$name]) {
            throw "$($module.Name) entry $name has different parameters"
        }
    }
    $count += $windows.Count
}
Write-Output "Matched $count PTX entry signatures across $($modules.Count) modules."
