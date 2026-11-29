<#
.SYNOPSIS
  Register a per-user scheduled task that runs `atrox goal resume --all` at logon and
  restarts it when it fails (the Windows counterpart of atrox-goals.service).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File docs\service\register-atrox-goals.ps1
  Start-ScheduledTask -TaskName 'ATROX goals'          # start it now
  Unregister-ScheduledTask -TaskName 'ATROX goals'     # remove it

  No administrator rights are needed: the task runs as you, only while you are logged
  on. Paused and blocked goals stay as they are: they wait for you.
#>
param(
    [string]$Atrox = (Get-Command atrox -ErrorAction Stop).Source,
    [string]$Rescan = '5m',
    [string]$TaskName = 'ATROX goals'
)

$action = New-ScheduledTaskAction -Execute $Atrox `
    -Argument "goal resume --all --all-workspaces --rescan $Rescan"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
# Give Docker Desktop and the model server a moment to start.
$trigger.Delay = 'PT1M'
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartInterval (New-TimeSpan -Minutes 1) -RestartCount 999 `
    -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal `
    -Description 'ATROX goals: resume every goal that can run, after a crash or a reboot.' `
    -Force | Out-Null
Write-Output "registered '$TaskName': $Atrox goal resume --all --all-workspaces --rescan $Rescan"
