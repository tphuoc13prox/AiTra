# Gate 2 (reader) from start to finish: verify batch A, three predictions, one scoring call.
# Runbook: docs/runbook-test-days.md section 2. Rules: ADR-0003 sections 4-5 and amendment 2026-12-13g.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gate2.ps1 -Commit <sha> -Launch
#
# -Launch starts the chain hidden and detached, then returns. The same command resumes after a sleep, a crash
# or a kill: finished systems are skipped, finished images are kept. Progress: <DataRoot>\scratch\gate2\chain.log.
# Keep this file ASCII: Windows PowerShell 5.1 reads it without a BOM.
#
# Exit codes: 0 scored (now or earlier), 2 GPU busy, 3 refused before predicting, 4 a prediction step failed or
# is incomplete (run it again), 5 scoring failed (do NOT run again: coordinator), 6 already running.
param(
    [Parameter(Mandatory = $true)][string]$Commit,   # its src\ must be what is checked out, at every launch
    [switch]$Launch,
    [string]$DataRoot = "D:\AiTraData",              # a dry run points this at a fake folder
    [string]$Adapter = "D:\AiTraData\checkpoints\reader\reader-ft\step-01198",
    [string]$AdapterSha256 = "e6abfbaa4085c03b7d22353c2ce04753f248188a627c3501fa2c282b95e399e8",
    [string]$Manifest = "results\test-set\manifest-A.json",
    [string]$Python = "C:\Users\phanp\miniconda3\envs\aitra\python.exe",
    [int]$GpuWaitMinutes = 30
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$dir = "$DataRoot\scratch\gate2"                     # chain log, stdout of the steps that show no metric early
$log = "$dir\chain.log"
$pidFile = "$dir\current.pid"
$g2 = "$DataRoot\real\predictions\gate2"
New-Item -ItemType Directory -Force $dir | Out-Null

if ($Launch) {
    # WMI: the chain is not a child of the terminal or session that starts it
    $cmd = "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`"" +
        " -Commit $Commit -DataRoot `"$DataRoot`" -Adapter `"$Adapter`" -AdapterSha256 $AdapterSha256" +
        " -Manifest `"$Manifest`" -Python `"$Python`" -GpuWaitMinutes $GpuWaitMinutes"
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $cmd; CurrentDirectory = $repo; ProcessStartupInformation = $si }
    if ($r.ReturnValue -ne 0) { "launch failed, code $($r.ReturnValue)"; exit 1 }
    "gate2 chain started hidden, pid $($r.ProcessId); log: $log"
    exit 0
}

function Write-Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -Append -Encoding utf8 $log }
function Stop-Chain($code, $m) { Write-Log "STOP ($code): $m"; exit $code }

# Runs python, waits, returns its exit code. Output goes to $out.<n>.log so a resume overwrites nothing.
function Invoke-Py($name, [string[]]$argList, $outDir = $dir) {
    New-Item -ItemType Directory -Force $outDir | Out-Null
    $n = 1; while (Test-Path "$outDir\$name.$n.log") { $n++ }
    $script:lastLog = "$outDir\$name.$n.log"
    $quoted = $argList | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }
    $p = Start-Process -FilePath $Python -ArgumentList $quoted -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $script:lastLog -RedirectStandardError "$outDir\$name.$n.err.log"
    $null = $p.Handle                                # keeps ExitCode readable after exit
    "$($p.Id)" | Out-File -Encoding ascii $pidFile
    $p.WaitForExit()
    Remove-Item $pidFile -ErrorAction SilentlyContinue
    return $p.ExitCode
}
function Get-LastOutput { (Get-Content $script:lastLog -Encoding utf8 | Where-Object { $_ }) -join " | " }

# git writes to stderr in normal use; under "Stop" PowerShell 5.1 would turn that into an error
function Invoke-Git([string[]]$a) {
    $ErrorActionPreference = "Continue"
    $o = & git -C $repo @a 2>$null
    return @{ code = $LASTEXITCODE; out = (@($o) -join "`n") }
}
function Assert-Code {
    if ((Invoke-Git @("diff", "--quiet", $Commit, "--", "src", "scripts")).code -ne 0) {
        Stop-Chain 3 "src or scripts differ from $Commit" }
    if ((Invoke-Git @("status", "--porcelain", "--", "src", "scripts")).out) {
        Stop-Chain 3 "src or scripts have uncommitted or untracked files" }
}
function Wait-Gpu($name) {
    $ErrorActionPreference = "Continue"
    $deadline = (Get-Date).AddMinutes($GpuWaitMinutes)
    while ($true) {
        $used = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        $apps = @(& nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>$null | Where-Object { $_ -match "python" })
        if ($used -match '^\d+$' -and [int]$used -lt 600 -and $apps.Count -eq 0) {
            Write-Log "GPU free ($used MiB used); $name takes it"; return }
        if ((Get-Date) -ge $deadline) { Stop-Chain 2 "GPU not free within $GpuWaitMinutes min ($used MiB used, $($apps.Count) python processes)" }
        Write-Log "waiting for the GPU: $used MiB used, $($apps.Count) python processes"
        Start-Sleep -Seconds 30
    }
}

# One chain at a time. The handle closes with the process, so a killed chain leaves no stale lock.
try { $lockFile = [IO.File]::Open("$dir\chain.lock", "OpenOrCreate", "ReadWrite", "None") }
catch { Write-Log "another gate2 chain is running; this one did nothing"; exit 6 }

try {
    Write-Log "---- chain started (pid $PID), commit $Commit, data $DataRoot"
    if (Test-Path $pidFile) {   # a step that outlived a killed chain would write the same files
        $old = Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
        if ($old -and $old.ProcessName -eq "python") { Stop-Chain 6 "python pid $($old.Id) of an earlier chain is still running" }
    }
    # no idle sleep while the chain runs; ends with this process (closing the lid still sleeps)
    Add-Type -Namespace AiTra -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
    [void][AiTra.Power]::SetThreadExecutionState([uint32]2147483649)

    $env:AITRA_DATA = $DataRoot
    $env:PYTHONPATH = "src"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
    $env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"; $env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = "1"

    # 1. committed code, committed manifest, intact batch, same run as before
    Assert-Code
    if ((Invoke-Git @("ls-files", "--error-unmatch", "--", $Manifest)).code -ne 0 -or
        (Invoke-Git @("diff", "--quiet", "HEAD", "--", $Manifest)).code -ne 0) { Stop-Chain 3 "$Manifest is not committed" }
    $c = Invoke-Py "lock" @("scripts\gate2_guard.py", "lock", "--pred", $g2, "--manifest", $Manifest,
        "--adapter", $Adapter, "--adapter-sha256", $AdapterSha256, "--commit", $Commit)
    Write-Log (Get-LastOutput)
    if ($c -eq 3) { exit 0 }
    if ($c -ne 0) { Stop-Chain 3 "the guard refused or failed (code $c), see $script:lastLog" }
    $c = Invoke-Py "verify" @("scripts\hash_test_set.py", "--verify", $Manifest, "--write-ids", "$g2\ids.txt")
    if ($c -ne 0) { Stop-Chain 3 "batch A does not match its manifest, see $script:lastLog" }
    Write-Log "batch A matches its manifest"

    # 2. predictions. Their stdout counts valid outputs, which is a metric, so it stays under real\ until scoring.
    $images = "$DataRoot\real\images"
    $steps = @(
        @{ name = "finetuned"; gpu = $true; args = @("-m", "aitra.reader.infer", "--adapter", $Adapter, "--images", $images, "--ids", "$g2\ids.txt", "--out", "$g2\ft", "--resume") },
        @{ name = "zeroshot"; gpu = $true; args = @("-m", "aitra.reader.infer", "--adapter", "none", "--images", $images, "--ids", "$g2\ids.txt", "--out", "$g2\zs", "--resume") },
        @{ name = "ocr_regex"; gpu = $false; args = @("-m", "aitra.reader.ocr_regex", "--images", $images, "--out", "$g2\ocr") }
    )
    foreach ($s in $steps) {
        $c = Invoke-Py "status-$($s.name)" @("scripts\gate2_guard.py", "status", "--pred", $g2, "--system", $s.name)
        $before = Get-LastOutput
        if ($c -eq 0) { Write-Log "$before; skipped"; continue }
        if ($c -ne 1) { Stop-Chain 3 "$before (guard code $c)" }
        Assert-Code
        if ($s.gpu) { Wait-Gpu $s.name }
        $what = "predict:reader $($s.name)"
        if ($before -notmatch ": 0 of") {
            $what += if ($s.gpu) { " RESUME keeps finished images" } else { " RESTART same frozen rules" } }
        $c = Invoke-Py "look-$($s.name)" @("-m", "aitra.eval.looklog", "--who", "S1", "--gate", "gate2", "--what", $what, "--manifest", $Manifest.Replace("\", "/"))
        if ($c -ne 0) { Stop-Chain 4 "look-log row for $($s.name) failed; nothing was predicted" }
        Write-Log "$($s.name) started ($before)"
        $c = Invoke-Py $s.name $s.args "$g2\logs"
        Write-Log "$($s.name) exited with code $c"
        $done = Invoke-Py "status-$($s.name)" @("scripts\gate2_guard.py", "status", "--pred", $g2, "--system", $s.name)
        Write-Log (Get-LastOutput)
        if ($c -ne 0 -or $done -ne 0) { Stop-Chain 4 "$($s.name) is not complete; launch the same command again to resume" }
    }

    # 3. one scoring call. Never retried here: a second one needs the coordinator's --rerun-reason.
    Assert-Code
    $c = Invoke-Py "score" @("-m", "aitra.eval.run", "reader", "--name", "gate2-reader", "--gate", "gate2", "--who", "S1+S5",
        "--manifest", $Manifest, "--gold", "$DataRoot\real\labels", "--system", "finetuned=$g2\ft",
        "--baseline", "zeroshot=$g2\zs", "--baseline", "ocr_regex=$g2\ocr", "--require-predict-looks")
    if ($c -ne 0) { Stop-Chain 5 "scoring failed (code $c), see $script:lastLog and the .err.log next to it" }
    Get-Content $script:lastLog -Encoding utf8 | ForEach-Object { Write-Log "  $_" }
    Write-Log "DONE: commit results\gate2-reader\reader.json and results\test-set-looks.csv"
    exit 0
}
catch { Write-Log "STOP (1): $($_.Exception.Message)"; exit 1 }
finally { $lockFile.Close() }
