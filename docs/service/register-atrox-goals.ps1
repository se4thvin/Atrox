<#
.SYNOPSIS
  Register a per-user scheduled task that keeps `atrox goal resume --all` running
  from logon on (the Windows counterpart of atrox-goals.service).

.DESCRIPTION
  The task runs run-atrox-goals.ps1 (copied to %LOCALAPPDATA%\atrox), a loop that
  starts atrox again after every exit with a bounded back-off (10 s doubling to
  10 min). Task Scheduler's own "restart on failure" is not used: it does not run a
  task again after its program exits with an error. The task starts at logon (one
  minute late, for Docker Desktop and the model server) and again every 5 minutes;
  a start while it already runs is ignored (IgnoreNew), so if the loop itself is
  killed it is back within 5 minutes. No administrator rights are needed: the task
  runs as you, only while you are logged on. Paused and blocked goals stay as they
  are: they wait for you. The log is %LOCALAPPDATA%\atrox\goals-service.log.

  The goals' sessions use accept-edits (workspace edits run; pushes, host-executed
  files and outward tools block the goal for you) unless your config sets a mode;
  pass -Arguments with '--permission-mode', 'default' (or 'plan') for a stricter one.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File docs\service\register-atrox-goals.ps1
  Start-ScheduledTask -TaskName 'ATROX goals'          # start it now
  Unregister-ScheduledTask -TaskName 'ATROX goals'     # remove it
#>
param(
    [string]$Atrox = (Get-Command atrox -ErrorAction Stop).Source,
    [string]$Rescan = '5m',
    [string]$TaskName = 'ATROX goals',
    [string[]]$Arguments = @('goal', 'resume', '--all', '--all-workspaces', '--rescan', $Rescan),
    [int]$RepeatMinutes = 5
)

$home_dir = Join-Path $env:LOCALAPPDATA 'atrox'
New-Item -ItemType Directory -Force -Path $home_dir | Out-Null
$loop = Join-Path $home_dir 'run-atrox-goals.ps1'
Copy-Item -Force (Join-Path $PSScriptRoot 'run-atrox-goals.ps1') $loop

$quoted = ($Arguments | ForEach-Object { "'" + ($_ -replace "'", "''") + "'" }) -join ','
$command = "& '$($loop -replace "'", "''")' -Atrox '$($Atrox -replace "'", "''")' -Arguments $quoted"
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -Command `"$command`""

$logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$logon.Delay = 'PT1M'
# Every few minutes, for ever: brings the loop back if it was killed.
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $RepeatMinutes)
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($logon, $repeat) `
    -Settings $settings -Principal $principal `
    -Description 'ATROX goals: resume every goal that can run, after a crash or a reboot.' `
    -Force | Out-Null
Write-Output "registered '$TaskName': $loop -Atrox $Atrox $($Arguments -join ' ')"
