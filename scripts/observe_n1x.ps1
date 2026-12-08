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
    [pscustomobject]@{utc=[DateTime]::UtcNow.ToString('o');pid=$EnginePid;ac=$state.line;battery_pct=$state.percent;battery_saver=$state.saver;local=$v['local usage'];dedicated=$v['dedicated usage'];shared=$v['shared usage'];host_free=$v['available bytes'];commit_free=($v['commit limit']-$v['committed bytes']);working_set=$p.WorkingSet64} | Export-Csv -NoTypeInformation -Append -Path $OutFile
    $p.Refresh()
    Start-Sleep 2
}
