# FT-2 of the split parser from start to finish: check the data, train, predict, choose the epoch, apply the rule.
# Plan: docs/experiments/parser-ft-plan.md, Amendments 2026-12-14c to 14e. Nothing here touches D:\AiTraData\real.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\ft2.ps1 -Commit <sha> -TrainSha256 <sha> -Launch   # start or resume
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\ft2.ps1 -Pause      # clean stop: within a step or batch
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\ft2.ps1 -Commit <sha> -DryRun -Launch     # throwaway, a few steps
#
# Training saves a checkpoint every 50 steps, at each epoch end and on -Pause. Finished steps are skipped on a resume.
# Progress: D:\AiTraData\scratch\ft2\chain.log (dry run: scratch\ft2-dry). Keep this file ASCII (Windows PowerShell 5.1).
#
# Exit codes: 0 done (the decision is in the log), 2 GPU busy, 3 refused, 4 a step failed (run it again),
# 6 already running, 7 paused.
param(
    [string]$Commit,                                 # its src\ and scripts\ must be what is checked out
    [string]$TrainSha256,                            # printed by: python -m aitra.parser.ft2_run data
    [switch]$Launch,
    [switch]$Pause,
    [switch]$DryRun,
    [string]$DataRoot = "D:\AiTraData",
    [string]$Python = "C:\Users\phanp\miniconda3\envs\aitra\python.exe",
    [string]$HfHome = "D:\AiTraData\hf",              # the parser base is here, not in the default cache
    [int]$GpuWaitMinutes = 60
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$run = if ($DryRun) { "ft2-dry" } else { "ft2" }
$dir = "$DataRoot\scratch\$run"
$data = if ($DryRun) { "$dir\data" } else { "$DataRoot\synthetic\splits\v1-clean\ft2-final" }
$pred = "$dir\pred"
$res = "$dir\results"                                # outside git, so the tree stays clean; S3 copies it after the run
New-Item -ItemType Directory -Force $dir | Out-Null
. "$PSScriptRoot\gate_common.ps1"

if ($Pause) {
    $l = Open-ChainLock
    if ($l) { $l.Close(); "no $run chain is running, nothing to pause"; exit 1 }
    Get-Date -Format 'yyyy-MM-dd HH:mm:ss' | Out-File -Encoding ascii $pauseFile
    "pause requested: training stops after the current step with a checkpoint, prediction after the current batch"
    exit 0
}
if (-not $Commit) { "-Commit is required"; exit 1 }
if (-not $DryRun -and -not $TrainSha256) { "-TrainSha256 is required"; exit 1 }
if ($Launch) {
    $a = "-Commit $Commit -DataRoot `"$DataRoot`" -Python `"$Python`" -HfHome `"$HfHome`" -GpuWaitMinutes $GpuWaitMinutes"
    if ($TrainSha256) { $a += " -TrainSha256 $TrainSha256" }
    if ($DryRun) { $a += " -DryRun" }
    Start-Hidden $PSCommandPath $a
    exit 0
}

# A GPU step: skip nothing here, wait for the GPU, run, and turn exit code 7 into a clean pause of the chain.
function Invoke-Gpu($name, [string[]]$argList) {
    Stop-IfPaused
    Assert-Code
    Wait-Gpu $name
    Write-Log "$name started"
    $c = Invoke-Py $name ($argList + @("--stop-file", $pauseFile))
    Write-Log "$name exited with code $c"
    if ($c -eq 7) { Stop-IfPaused; Stop-Chain 4 "$name stopped without a pause request" }
    if ($c -ne 0) { Stop-Chain 4 "$name failed, see $script:lastLog and the .err.log next to it; launch the same command again" }
}
function Invoke-Pred($name, $split, $adapter) {
    $out = "$pred\$name.jsonl"
    $st = @("-m", "aitra.parser.ft2_run", "status", "--out", $out, "--adapter", $adapter)
    $c = Invoke-Py "status-$name" $st
    Write-Log (Get-LastOutput)
    if ($c -eq 0) { return }
    if ($c -ne 1) { Stop-Chain 3 "predictions of another adapter are in $out" }
    $a = @("-m", "aitra.parser.infer", "--system", "llm", "--adapter", $adapter, "--split", $split, "--out", $out, "--batch-size", "16")
    if ($DryRun) { $a += @("--limit", "32") }
    Invoke-Gpu $name $a
    if ((Invoke-Py "status-$name" $st) -ne 0) { Stop-Chain 4 "$(Get-LastOutput); launch the same command again" }
}

$lockFile = Open-ChainLock
if (-not $lockFile) { Write-Log "another $run chain is running; this one did nothing"; exit 6 }
try {
    Enter-Chain
    $env:HF_HOME = $HfHome
    Assert-Code

    # 1. the data: audited, and the file that was approved
    if (-not $DryRun) {
        $c = Invoke-Py "check" @("-m", "aitra.parser.ft2_run", "check", "--train-sha256", $TrainSha256)
        if ($c -ne 0) { Stop-Chain 3 "the data check refused, see the .err.log next to $script:lastLog" }
        Write-Log (Get-LastOutput)
    }

    # 2. training, from the base model with FT-1's settings. Both epoch-end checkpoints are kept.
    $c = Invoke-Py "epochs" @("-m", "aitra.parser.ft2_run", "epochs", "--run", $run)
    if ($c -ne 0) {
        $t = @("-m", "aitra.parser.train", "--run-name", $run, "--train-file", "$data\pairs_train.jsonl", "--micro-batch", "4", "--resume",
            "--log-dir", $res)
        Invoke-Gpu "train" $t
    } else { Write-Log "training is already complete" }
    $ep = @{}
    foreach ($e in 1, 2) {
        if ((Invoke-Py "epochs" @("-m", "aitra.parser.ft2_run", "epochs", "--run", $run, "--epoch", "$e")) -ne 0) {
            Stop-Chain 4 "training is not complete: $(Get-LastOutput)" }
        $ep[$e] = Get-LastOutput
        Write-Log "epoch $e checkpoint: $($ep[$e])"
    }

    # 3. both epochs on dev, the choice, then the chosen one on the other three sets
    foreach ($e in 1, 2) { Invoke-Pred "ep$e-dev" "dev" $ep[$e] }
    $common = @("--run", $run, "--pred", $pred, "--data", $data)
    if ($DryRun) { $common += "--partial" }
    $c = Invoke-Py "select" (@("-m", "aitra.parser.ft2_run", "select", "--out", "$res\ft2-selected.json") + $common)
    if ($c -ne 0) { Stop-Chain 4 "selection failed, see the .err.log next to $script:lastLog" }
    $best = Get-LastOutput
    Write-Log "chosen: $best"
    foreach ($s in "dev_unseen", "speaker", "shared") { Invoke-Pred $s $s $best }

    # 4. the rule of the plan
    $c = Invoke-Py "decide" (@("-m", "aitra.parser.ft2_run", "decide", "--selected", "$res\ft2-selected.json", "--out", "$res\ft2-decision.json") + $common)
    if ($c -ne 0) { Stop-Chain 4 "the decision step failed, see the .err.log next to $script:lastLog" }
    Get-Content $script:lastLog -Encoding utf8 | ForEach-Object { Write-Log "  $_" }
    Write-Log "DONE: S3 copies $res to results\parser-ft\, commits and reports. The app and Gate 3 still use FT-1."
    exit 0
}
catch { Write-Log "STOP (1): $($_.Exception.Message)"; exit 1 }
finally { $lockFile.Close() }
