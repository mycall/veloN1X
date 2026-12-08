[CmdletBinding()]
param([Parameter(Mandatory)][int]$EnginePid, [Parameter(Mandatory)][string]$OutFile)
$ErrorActionPreference = 'Stop'
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class N1xPower {
    [StructLayout(LayoutKind.Sequential)] public struct State {
        public byte line, flag, percent, saver; public Int32 remaining, lifetime;
    }
    [StructLayout(LayoutKind.Sequential)] public struct Battery {
        public byte ac, present, charging, discharging, reserved1, reserved2, reserved3, tag;
        public UInt32 maxCapacity, remaining; public Int32 rate; public UInt32 time, alert1, alert2;
    }
    [DllImport("powrprof.dll")] static extern int CallNtPowerInformation(int level, IntPtr input, uint size, out Battery state, int outputSize);
    public static double? DischargeWatts() {
        Battery b;
        if (CallNtPowerInformation(5, IntPtr.Zero, 0, out b, Marshal.SizeOf(typeof(Battery))) != 0 ||
            b.ac != 0 || b.discharging == 0 || b.rate >= 0 || b.rate == Int32.MinValue) return null;
        return -b.rate / 1000.0;
    }
    [DllImport("kernel32.dll")] static extern bool GetSystemPowerStatus(out State s);
    public static State Get() { State s; if (!GetSystemPowerStatus(out s)) throw new Exception("GetSystemPowerStatus"); return s; }
}
'@
$p=Get-Process -Id $EnginePid
$paths=@("\GPU Process Memory(pid_$($EnginePid)_*)\Local Usage","\GPU Process Memory(pid_$($EnginePid)_*)\Dedicated Usage","\GPU Process Memory(pid_$($EnginePid)_*)\Shared Usage",'\Memory\Available Bytes','\Memory\Committed Bytes','\Memory\Commit Limit')
while (!$p.HasExited) {
    $v=@{}
    try { foreach ($sample in (Get-Counter -Counter $paths -ErrorAction Stop).CounterSamples) {
        $key=$sample.Path.Substring($sample.Path.LastIndexOf('\')+1)
        $v[$key]+=[int64]$sample.CookedValue
    } } catch { if ($p.HasExited) { break }; Write-Warning $_; Start-Sleep 2; continue }
    $state=[N1xPower]::Get()
    [pscustomobject]@{utc=[DateTime]::UtcNow.ToString('o');pid=$EnginePid;ac=$state.line;battery_pct=$state.percent;battery_saver=$state.saver;battery_discharge_w=[N1xPower]::DischargeWatts();local=$v['local usage'];dedicated=$v['dedicated usage'];shared=$v['shared usage'];host_free=$v['available bytes'];commit_free=($v['commit limit']-$v['committed bytes']);working_set=$p.WorkingSet64} | Export-Csv -NoTypeInformation -Append -Path $OutFile
    $p.Refresh()
    Start-Sleep 2
}
