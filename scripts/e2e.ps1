# End-to-end evaluation from start to finish: verify batch A, run the app's pipeline (photo + sentence -> amounts,
# no human correction) on the bills that have a sentence, then one scoring call. Runbook: docs/runbook-test-days.md
# section 4. Rules: ADR-0003 sections 4, 5 and 7. Same pattern as gate3.ps1.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\e2e.ps1 -Commit <sha> -Launch   # start or resume
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\e2e.ps1 -Pause                  # stop after this bill
#
# Bills already written are kept on a resume; each bill is independent and a new process warms up again before
# it times anything. Progress: <DataRoot>\scratch\e2e\chain.log. Keep this file ASCII (Windows PowerShell 5.1).
#
# Exit codes: 0 done (now or earlier), 2 GPU busy, 3 refused, 4 the prediction run failed (run it again),
# 5 scoring failed (do NOT run again: coordinator), 6 already running, 7 paused.
param(
    [string]$Commit,                                 # its src\ and scripts\ must be what is checked out
    [switch]$Launch,
    [switch]$Pause,
    [string]$DataRoot = "D:\AiTraData",              # a dry run points this at a fake folder
    [string]$Manifest = "results\test-set\manifest-A.json",
    [string]$Python = "C:\Users\phanp\miniconda3\envs\aitra\python.exe",
    [string]$ReaderAdapter = "D:\AiTraData\checkpoints\reader\reader-ft\step-01198",   # the reader of Gate 2
    [string]$ReaderSha256 = "e6abfbaa4085c03b7d22353c2ce04753f248188a627c3501fa2c282b95e399e8",
    [string]$WarmupRoot = "D:\AiTraData\synthetic\receipts\v1",                      # synthetic, for the warm-up bill
    [string]$HfHome = "D:\AiTraData\hf",              # the parser base is here; the reader base is in the default cache
    [int]$GpuWaitMinutes = 30
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$dir = "$DataRoot\scratch\e2e"
$pe = "$DataRoot\real\predictions\e2e"
$labels = "$DataRoot\real\labels"
$images = "$DataRoot\real\images"
$parserAdapter = (Get-Content "$PSScriptRoot\gate3_adapter.json" -Raw | ConvertFrom-Json).adapter   # the parser of Gate 3
$result = "results\e2e\e2e.json"
New-Item -ItemType Directory -Force $dir | Out-Null
. "$PSScriptRoot\gate_common.ps1"

if ($Pause) { Request-Pause; exit 0 }
if (-not $Commit) { "-Commit is required"; exit 1 }
if ($Launch) {
    Start-Hidden $PSCommandPath ("-Commit $Commit -DataRoot `"$DataRoot`" -Manifest `"$Manifest`" -Python `"$Python`" " +
        "-ReaderAdapter `"$ReaderAdapter`" -ReaderSha256 $ReaderSha256 -WarmupRoot `"$WarmupRoot`" -HfHome `"$HfHome`" -GpuWaitMinutes $GpuWaitMinutes")
    exit 0
}

$lockFile = Open-ChainLock
if (-not $lockFile) { Write-Log "another e2e chain is running; this one did nothing"; exit 6 }
try {
    Enter-Chain
    $env:HF_HOME = $HfHome
    # the app's chains: fine-tuned reader, OCR+regex if it fails; fine-tuned parser, keyword rules v3 if it fails
    $env:AITRA_READER = "vlm,ocr"; $env:AITRA_PARSER = "llm"
    $env:AITRA_READER_ADAPTER = $ReaderAdapter; $env:AITRA_PARSER_ADAPTER = $parserAdapter
    Remove-Item Env:\AITRA_GPU_BUDGET_GIB -ErrorAction SilentlyContinue   # the app default, both models loaded

    # 1. committed code, committed manifest, intact batch, same run as before
    Assert-Code
    Assert-Manifest
    $c = Invoke-Py "lock" @("scripts\e2e_guard.py", "lock", "--pred", $pe, "--manifest", $Manifest, "--labels", $labels,
        "--commit", $Commit, "--reader-adapter", $ReaderAdapter, "--reader-sha256", $ReaderSha256,
        "--reader-chain", $env:AITRA_READER, "--parser-chain", $env:AITRA_PARSER)
    Write-Log (Get-LastOutput)
    if ($c -eq 3) { exit 0 }
    if ($c -ne 0) { Stop-Chain 3 "the guard refused or failed (code $c), see $script:lastLog" }
    $c = Invoke-Py "verify" @("scripts\hash_test_set.py", "--verify", $Manifest)
    if ($c -ne 0) { Stop-Chain 3 "batch A does not match its manifest, see $script:lastLog" }
    Write-Log "batch A matches its manifest"

    # 2. predictions. Their output stays under real\ until scoring.
    $c = Invoke-Py "status" @("scripts\e2e_guard.py", "status", "--pred", $pe)
    $before = Get-LastOutput
    if ($c -eq 0) { Write-Log "$before; skipped" }
    elseif ($c -ne 1) { Stop-Chain 3 "$before (guard code $c)" }
    else {
        Stop-IfPaused
        Assert-Code
        Wait-Gpu "pipeline"
        $what = "predict:e2e pipeline"
        if ($before -match "interrupted") { $what += " RESUME, bills already written kept, same locked settings" }
        $c = Invoke-Py "look" @("-m", "aitra.eval.looklog", "--who", "S5", "--gate", "e2e", "--what", $what, "--manifest", $Manifest.Replace("\", "/"))
        if ($c -ne 0) { Stop-Chain 4 "look-log row failed; nothing was predicted" }
        Write-Log "pipeline started ($before)"
        $c = Invoke-Py "pipeline" @("-m", "aitra.eval.e2e_predict", "--ids", "$pe\ids.txt", "--images", $images,
            "--labels", $labels, "--out", "$pe\e2e.jsonl", "--warmup-root", $WarmupRoot, "--resume", "--stop-file", $pauseFile) "$pe\logs"
        Write-Log "pipeline exited with code $c"
        $done = Invoke-Py "status" @("scripts\e2e_guard.py", "status", "--pred", $pe)
        Write-Log (Get-LastOutput)
        if ($c -eq 7) { Stop-IfPaused; Stop-Chain 7 "paused after a bill; the same command continues" }
        if ($c -ne 0 -or $done -ne 0) { Stop-Chain 4 "the pipeline run is not complete; launch the same command again" }
    }
    Stop-IfPaused

    # 3. one scoring call. Never retried here: a second one needs the coordinator's --rerun-reason.
    Assert-Code
    $c = Invoke-Py "score" @("-m", "aitra.eval.run", "e2e", "--name", "e2e", "--gate", "e2e", "--who", "S5",
        "--manifest", $Manifest, "--gold", $labels, "--system", "pipeline=$pe\e2e.jsonl", "--require-predict-looks")
    if ($c -ne 0) { Stop-Chain 5 "scoring failed (code $c), see $script:lastLog and the .err.log next to it" }
    Get-Content $script:lastLog -Encoding utf8 | ForEach-Object { Write-Log "  $_" }
    # load time is reported once (ADR-0003 section 7); the meta holds settings and timings only, no bill content
    Copy-Item "$pe\e2e.meta.json" "$repo\results\e2e\pipeline-meta.json"
    $m = (Get-Content "$pe\e2e.meta.json" -Raw -Encoding utf8 | ConvertFrom-Json).provenance.config
    Write-Log "  models loaded in $($m.load_s_last_process) s (last process); warm-up bill $($m.warmup.latency_s) s, not counted"
    Write-Log "DONE: commit results\e2e\ and results\test-set-looks.csv"
    exit 0
}
catch { Write-Log "STOP (1): $($_.Exception.Message)"; exit 1 }
finally { $lockFile.Close() }
