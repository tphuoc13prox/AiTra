# Shared parts of the gate chains (dot-sourced by gate3.ps1). gate2.ps1 keeps its own copy: it is left as it was run.
# The caller sets: $Commit $DataRoot $Python $Manifest $GpuWaitMinutes $repo $dir (log folder) and calls Enter-Chain.
# Keep this file ASCII: Windows PowerShell 5.1 reads it without a BOM.
$log = "$dir\chain.log"
$pidFile = "$dir\current.pid"
$pauseFile = "$dir\pause.request"

function Write-Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -Append -Encoding utf8 $log }
function Stop-Chain($code, $m) { Write-Log "STOP ($code): $m"; exit $code }

# Starts a chain script hidden through WMI, so it is not a child of the terminal or session that starts it.
function Start-Hidden($script, $arguments) {
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`" $arguments"
        CurrentDirectory = $repo; ProcessStartupInformation = $si }
    if ($r.ReturnValue -ne 0) { "launch failed, code $($r.ReturnValue)"; exit 1 }
    "chain started hidden, pid $($r.ProcessId); log: $log"
}

# The handle closes with the process, so a killed chain leaves no stale lock. $null = another chain holds it.
function Open-ChainLock { try { return [IO.File]::Open("$dir\chain.lock", "OpenOrCreate", "ReadWrite", "None") } catch { return $null } }

# -Pause: ask a running chain to stop after the system it is working on.
function Request-Pause {
    $l = Open-ChainLock
    if ($l) { $l.Close(); "no chain is running, nothing to pause"; exit 1 }
    Get-Date -Format 'yyyy-MM-dd HH:mm:ss' | Out-File -Encoding ascii $pauseFile
    "pause requested: the chain stops when the current system is complete, before the next one or the scoring"
}
function Stop-IfPaused {
    if (Test-Path $pauseFile) {
        Remove-Item $pauseFile
        Write-Log "PAUSED (7) as requested, between systems; nothing is running. The same command continues"
        exit 7
    }
}

function Enter-Chain {
    Write-Log "---- chain started (pid $PID), commit $Commit, data $DataRoot"
    # a request from before this start is old; a newer one was accepted while we were starting and must count
    if ((Test-Path $pauseFile) -and (Get-Item $pauseFile).LastWriteTime -lt (Get-Process -Id $PID).StartTime) { Remove-Item $pauseFile }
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
}

# Runs python, waits, returns its exit code. Output goes to <outDir>\<name>.<n>.log, so nothing is overwritten.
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
function Assert-Manifest {
    if ((Invoke-Git @("ls-files", "--error-unmatch", "--", $Manifest)).code -ne 0 -or
        (Invoke-Git @("diff", "--quiet", "HEAD", "--", $Manifest)).code -ne 0) { Stop-Chain 3 "$Manifest is not committed" }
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
