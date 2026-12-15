# Gate 3 (split parser) from start to finish: verify batch S, four prediction runs, one scoring call, then the
# descriptive breakdown by name type. Runbook: docs/runbook-test-days.md section 3b. Rules: ADR-0003 sections 4-5
# and amendment 2026-12-14c. Settings: docs/experiments/parser-ft-plan.md (2026-12-13b, 2026-12-13f).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gate3.ps1 -Commit <sha> -Launch   # start or resume
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gate3.ps1 -Pause                  # stop after this system
#
# Finished systems are kept on a resume. An interrupted one starts over: it takes minutes, and continuing it would
# change its batches. Progress: <DataRoot>\scratch\gate3\chain.log. Keep this file ASCII (Windows PowerShell 5.1).
#
# Exit codes: 0 done (now or earlier), 2 GPU busy, 3 refused, 4 a prediction run failed (run it again),
# 5 scoring failed (do NOT run again: coordinator), 6 already running, 7 paused, 8 scored, but the breakdown failed.
param(
    [string]$Commit,                                 # its src\ and scripts\ must be what is checked out
    [switch]$Launch,
    [switch]$Pause,
    [string]$DataRoot = "D:\AiTraData",              # a dry run points this at a fake folder
    [string]$Manifest = "results\test-set\manifest-S.json",
    [string]$Python = "C:\Users\phanp\miniconda3\envs\aitra\python.exe",
    [string]$HfHome = "D:\AiTraData\hf",              # the parser base is here, not in the default cache
    [int]$GpuWaitMinutes = 30
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$dir = "$DataRoot\scratch\gate3"
$g3 = "$DataRoot\real\predictions\gate3"
$tsv = "$DataRoot\real\sentences\test_sentences.tsv"
$adapter = (Get-Content "$PSScriptRoot\gate3_adapter.json" -Raw | ConvertFrom-Json).adapter   # the candidate, named there only
$result = "results\gate3-parser\parser.json"
$byName = "results\gate3-parser\by-name.json"
New-Item -ItemType Directory -Force $dir | Out-Null
. "$PSScriptRoot\gate_common.ps1"

if ($Pause) { Request-Pause; exit 0 }
if (-not $Commit) { "-Commit is required"; exit 1 }
if ($Launch) {
    Start-Hidden $PSCommandPath ("-Commit $Commit -DataRoot `"$DataRoot`" -Manifest `"$Manifest`" -Python `"$Python`" -HfHome `"$HfHome`" -GpuWaitMinutes $GpuWaitMinutes")
    exit 0
}

$lockFile = Open-ChainLock
if (-not $lockFile) { Write-Log "another gate3 chain is running; this one did nothing"; exit 6 }
try {
    Enter-Chain
    $env:HF_HOME = $HfHome

    # 1. committed code, committed manifest, intact batch, same run as before
    Assert-Code
    Assert-Manifest
    $c = Invoke-Py "lock" @("scripts\gate3_guard.py", "lock", "--pred", $g3, "--manifest", $Manifest, "--sentences", $tsv,
        "--commit", $Commit)
    Write-Log (Get-LastOutput)
    if ($c -eq 3) { exit 0 }
    $scored = $c -eq 4                               # only the breakdown is missing
    if ($c -ne 0 -and -not $scored) { Stop-Chain 3 "the guard refused or failed (code $c), see $script:lastLog" }
    $c = Invoke-Py "verify" @("scripts\hash_test_set.py", "--verify", $Manifest)
    if ($c -ne 0) { Stop-Chain 3 "batch S does not match its manifest, see $script:lastLog" }
    Write-Log "batch S matches its manifest"

    if (-not $scored) {
        # 2. predictions: id, items and sentence columns only, never the label
        $in = @("-m", "aitra.parser.infer", "--tsv", $tsv)
        $steps = @(
            @{ name = "finetuned"; gpu = $true; args = $in + @("--system", "llm", "--adapter", $adapter, "--out", "$g3\ft.jsonl") },
            @{ name = "zeroshot"; gpu = $true; args = $in + @("--system", "llm", "--adapter", "none", "--max-new-tokens", "512", "--out", "$g3\zs.jsonl") },
            @{ name = "rules"; gpu = $false; args = $in + @("--system", "rules", "--out", "$g3\rules.jsonl") },
            @{ name = "rules_v3"; gpu = $false; args = $in + @("--system", "rules-v3", "--out", "$g3\rules_v3.jsonl") }
        )
        foreach ($s in $steps) {
            $c = Invoke-Py "status-$($s.name)" @("scripts\gate3_guard.py", "status", "--pred", $g3, "--system", $s.name)
            $before = Get-LastOutput
            if ($c -eq 0) { Write-Log "$before; skipped"; continue }
            if ($c -ne 1) { Stop-Chain 3 "$before (guard code $c)" }
            Stop-IfPaused
            Assert-Code
            if ($s.gpu) { Wait-Gpu $s.name }
            $what = "predict:parser $($s.name)"
            if ($before -match "interrupted") { $what += " RESTART from zero, same locked settings" }
            $c = Invoke-Py "look-$($s.name)" @("-m", "aitra.eval.looklog", "--who", "S3", "--gate", "gate3", "--what", $what, "--manifest", $Manifest.Replace("\", "/"))
            if ($c -ne 0) { Stop-Chain 4 "look-log row for $($s.name) failed; nothing was predicted" }
            $c = Invoke-Py "reset-$($s.name)" @("scripts\gate3_guard.py", "reset", "--pred", $g3, "--system", $s.name)
            if ($c -ne 0) { Stop-Chain 4 "could not set the partial output of $($s.name) aside, see $script:lastLog" }
            Write-Log "$($s.name) started ($before)"
            $c = Invoke-Py $s.name $s.args "$g3\logs"
            Write-Log "$($s.name) exited with code $c"
            $done = Invoke-Py "status-$($s.name)" @("scripts\gate3_guard.py", "status", "--pred", $g3, "--system", $s.name)
            Write-Log (Get-LastOutput)
            if ($c -ne 0 -or $done -ne 0) { Stop-Chain 4 "$($s.name) is not complete; launch the same command again" }
        }
        Stop-IfPaused

        # 3. one scoring call. Never retried here: a second one needs the coordinator's --rerun-reason.
        Assert-Code
        $c = Invoke-Py "score" @("-m", "aitra.eval.run", "parser", "--name", "gate3-parser", "--gate", "gate3", "--who", "S3+S5",
            "--manifest", $Manifest, "--gold", $tsv, "--system", "finetuned=$g3\ft.jsonl", "--baseline", "rules=$g3\rules.jsonl",
            "--baseline", "rules_v3=$g3\rules_v3.jsonl", "--baseline", "zeroshot=$g3\zs.jsonl", "--require-predict-looks")
        if ($c -ne 0) { Stop-Chain 5 "scoring failed (code $c), see $script:lastLog and the .err.log next to it" }
        Get-Content $script:lastLog -Encoding utf8 | ForEach-Object { Write-Log "  $_" }
        Write-Log "  Gate 3 is decided by the rule against 'rules' (v2) only; the other baselines are informational"
    }

    # 4. descriptive: sentences with and without a multi-word name. Reads the scores already written.
    $c = Invoke-Py "by-name" @("-m", "aitra.parser.names_breakdown", "--result", $result, "--gold", $tsv, "--out", $byName,
        "--gate", "gate3", "--who", "S3+S5")
    if ($c -ne 0) { Stop-Chain 8 "scored, but the breakdown by name failed (code $c), see $script:lastLog. The same command retries it only" }
    Get-Content $script:lastLog -Encoding utf8 | ForEach-Object { Write-Log "  $_" }
    Write-Log "DONE: commit results\gate3-parser\ and results\test-set-looks.csv"
    exit 0
}
catch { Write-Log "STOP (1): $($_.Exception.Message)"; exit 1 }
finally { $lockFile.Close() }
