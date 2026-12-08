[CmdletBinding()]
param(
    [Parameter(Mandatory)][int]$EnginePid,
    [Parameter(Mandatory)][string]$OutFile
)
$ErrorActionPreference='Stop'
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class SparkRuntime {
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool IsWow64Process2(IntPtr process, out ushort machine, out ushort native);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool GetSystemCpuSetInformation(IntPtr buffer, uint length, out uint required, IntPtr process, uint flags);
    [DllImport("kernel32.dll")]
    public static extern bool IsProcessorFeaturePresent(uint feature);

    [DllImport("kernel32.dll", SetLastError=true)]
    static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
    [DllImport("kernel32.dll")]
    public static extern bool CloseHandle(IntPtr handle);
    public static IntPtr OpenForQuery(int pid) {
        IntPtr process = OpenProcess(0x1000, false, pid); // PROCESS_QUERY_LIMITED_INFORMATION
        if (process == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
        return process;
    }
    public static void RequireNativeArm64(IntPtr process) {
        ushort processMachine, nativeMachine;
        if (!IsWow64Process2(process, out processMachine, out nativeMachine))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        if (processMachine != 0 || nativeMachine != 0xaa64)
            throw new InvalidOperationException("Expected a native ARM64 process on ARM64 Windows");
    }

    public class Cpu {
        public ushort Group {get;set;}
        public byte LogicalIndex {get;set;}
        public byte CoreIndex {get;set;}
        public byte EfficiencyClass {get;set;}
    }

    public static List<Cpu> CpuSets(IntPtr process) {
        uint size;
        GetSystemCpuSetInformation(IntPtr.Zero, 0, out size, process, 0);
        if (size == 0) throw new Win32Exception(Marshal.GetLastWin32Error());
        var buffer = Marshal.AllocHGlobal(checked((int)size));
        try {
            uint written;
            if (!GetSystemCpuSetInformation(buffer, size, out written, process, 0))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            var cpus = new List<Cpu>();
            for (int offset = 0; offset < written;) {
                var item = IntPtr.Add(buffer, offset);
                int bytes = Marshal.ReadInt32(item);
                if (bytes < 8 || bytes > written - offset) throw new InvalidOperationException("Invalid CPU set record");
                if (Marshal.ReadInt32(item, 4) == 0) {
                    if (bytes < 20) throw new InvalidOperationException("Incomplete CPU set record");
                    cpus.Add(new Cpu { Group=(ushort)Marshal.ReadInt16(item,12), LogicalIndex=Marshal.ReadByte(item,14),
                        CoreIndex=Marshal.ReadByte(item,15), EfficiencyClass=Marshal.ReadByte(item,18) });
                }
                offset += bytes;
            }
            return cpus;
        } finally { Marshal.FreeHGlobal(buffer); }
    }
}
'@

function Get-PeMachine($path) {
    $stream=[IO.File]::Open($path,'Open','Read','ReadWrite')
    $r=[IO.BinaryReader]::new($stream)
    try {
        [void]$stream.Seek(60,'Begin')
        $pe=$r.ReadInt32()
        [void]$stream.Seek($pe,'Begin')
        if ($r.ReadUInt32() -ne 0x4550) { throw "Invalid PE signature in $path" }
        return ('0x{0:X4}' -f $r.ReadUInt16())
    } finally { $r.Dispose() }
}

$p=Get-Process -Id $EnginePid
if ($p.ProcessName -ne 'gb10_inference') { throw 'Select the running N1X engine' }
$handle=[SparkRuntime]::OpenForQuery($EnginePid)
try {
    [SparkRuntime]::RequireNativeArm64($handle)
    $cpuSets=[SparkRuntime]::CpuSets($handle)
} finally { [void][SparkRuntime]::CloseHandle($handle) }
$pe=Get-PeMachine $p.Path
if ($pe -ne '0xAA64') { throw "Unexpected engine PE machine $pe" }

# Inspect the images resolved by the live Windows loader, including dynamically loaded CUDA DLLs.
$modules=@(foreach ($m in $p.Modules) {
    if ($m.ModuleName -match '^(cu(bl(as|asLt)|dart|rand)|nv(cuda|rtc)|vcruntime|msvcp140)') {
        $machine=Get-PeMachine $m.FileName
        if ($m.ModuleName -match '^(cublas|cudart|curand|nvrtc)' -and $machine -notin '0xAA64','0xA64E') {
            throw "Unexpected toolkit DLL machine $machine for $($m.FileName)"
        }
        [pscustomobject]@{name=$m.ModuleName;machine=$machine;path=$m.FileName;version=$m.FileVersionInfo.FileVersion}
    }
})
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath
if (!$vs) { throw 'The ARM64 Visual C++ tools are required to inspect PE imports' }
$toolsVersion=(Get-Content (Join-Path $vs 'VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt') -Raw).Trim()
$dump=Join-Path $vs "VC/Tools/MSVC/$toolsVersion/bin/Hostarm64/arm64/dumpbin.exe"
$dependencies=& $dump /nologo /dependents $p.Path
if ($LASTEXITCODE) { throw 'dumpbin failed' }
$imports=@($dependencies | Where-Object { $_ -match '^\s+[\w.-]+\.dll\s*$' } | ForEach-Object {$_.Trim()})
if (!$imports.Count) { throw 'Empty PE import report' }
$sdk=Get-ChildItem (Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10/Include') -Directory |
    Where-Object { $_.Name -as [version] } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
$report=[ordered]@{
    image=(Split-Path $p.Path -Leaf);machine=$pe;windows_build=[Environment]::OSVersion.Version.ToString()
    msvc_tools=$toolsVersion;latest_installed_sdk=$sdk.Name
    cpu_sets=$cpuSets
    features=@{neon=[SparkRuntime]::IsProcessorFeaturePresent(19);rcpc=[SparkRuntime]::IsProcessorFeaturePresent(45)
               sve=[SparkRuntime]::IsProcessorFeaturePresent(46);sve2=[SparkRuntime]::IsProcessorFeaturePresent(47)}
    imports=$imports;loaded_runtime=$modules
}
$report | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 -LiteralPath $OutFile
