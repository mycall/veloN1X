[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ReferenceDirectory,
    [Parameter(Mandatory)][string]$ReferenceLog,
    [Parameter(Mandatory)][string]$CandidateDirectory,
    [Parameter(Mandatory)][string]$CandidateLog
)
$ErrorActionPreference = 'Stop'
function Read-Trace($directory,$log,$name) {
    $case=Get-Content -Raw -LiteralPath (Join-Path $directory "parity-$name.json") | ConvertFrom-Json
    $id=[regex]::Escape($case.reply.id)
    $match=Select-String -LiteralPath $log -Pattern "\[gen-ids\].* id=$id n=(\d+) ids=\[([\d, ]+)\]" | Select-Object -Last 1
    if (!$match) { throw "No generated-token trace for $name / $($case.reply.id) in $log" }
    $m=$match.Matches[0]
    $ids=@($m.Groups[2].Value.Split(',') | ForEach-Object { [uint32]$_.Trim() })
    if ($ids.Count -ne [int]$m.Groups[1].Value -or $ids.Count -ne $case.reply.usage.completion_tokens) { throw "Incomplete token trace for $name" }
    [pscustomobject]@{ids=$ids;body=$case.body}
}
foreach ($name in 'code','prose','long','multi') {
    $a=Read-Trace $ReferenceDirectory $ReferenceLog $name
    $b=Read-Trace $CandidateDirectory $CandidateLog $name
    foreach ($field in 'model','temperature','seed','max_tokens','chat_template_kwargs') {
        if (($a.body.$field|ConvertTo-Json -Compress) -cne ($b.body.$field|ConvertTo-Json -Compress)) {
            throw "Different $field for $name"
        }
    }
    if ($a.body.messages.Count -ne $b.body.messages.Count) { throw "Different message count for $name" }
    for ($i=0; $i -lt $a.body.messages.Count; $i++) {
        $left=$a.body.messages[$i]
        $right=$b.body.messages[$i]
        if ($left.role -cne $right.role -or $left.content -cne $right.content) { throw "Different message $i for $name" }
    }
    $n=[Math]::Min($a.ids.Count,$b.ids.Count)
    for ($i=0; $i -lt $n; $i++) {
        if ($a.ids[$i] -ne $b.ids[$i]) { throw "$name diverged at index $i ($($a.ids[$i]) vs $($b.ids[$i]))" }
    }
    if ($a.ids.Count -ne $b.ids.Count) { throw "$name completion length differs" }
    "$name matched all $n generated token IDs"
}
