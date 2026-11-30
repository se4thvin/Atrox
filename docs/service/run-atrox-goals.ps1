<#
.SYNOPSIS
  Keep `atrox goal resume --all` running: start it again when it exits, with a
  bounded back-off. The scheduled task of register-atrox-goals.ps1 runs this.

.DESCRIPTION
  Task Scheduler's "restart on failure" only covers a task that fails to *start*; it
  does not run a task again after its program exits with an error or is killed. So
  the task runs this loop instead. After every exit it waits MinDelaySeconds, doubled
  for each further exit in a row up to MaxDelaySeconds; a run that lasted at least
  HealthyAfterSeconds resets the wait. Exit code 3 ("stopped; the goals carry on")
  after Ctrl+C or a stop ends the loop. Every start and exit is logged to LogFile
  (kept under 1 MB). The task's repeating trigger starts this script again if it is
  killed itself; a second copy finds every goal locked and does nothing.

  The goals' sessions use accept-edits (workspace edits run; pushes, host-executed
  files and outward tools block the goal for you) unless your config sets a mode;
  add '--permission-mode', 'default' (or 'plan') to Arguments for a stricter one.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File run-atrox-goals.ps1 -Atrox C:\path\to\atrox.exe
#>
param(
    [Parameter(Mandatory = $true)][string]$Atrox,
    [string[]]$Arguments = @('goal', 'resume', '--all', '--all-workspaces', '--rescan', '5m'),
    [int]$MinDelaySeconds = 10,
    [int]$MaxDelaySeconds = 600,
    [int]$HealthyAfterSeconds = 600,
    [string]$LogFile = (Join-Path $env:LOCALAPPDATA 'atrox\goals-service.log')
)

$StoppedByUser = 3
New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null

function Write-ServiceLog([string]$Text) {
    if ((Test-Path $LogFile) -and (Get-Item $LogFile).Length -gt 1MB) {
        Move-Item -Force $LogFile "$LogFile.1"
    }
    Add-Content -Path $LogFile -Value "$(Get-Date -Format o) $Text"
}

$delay = $MinDelaySeconds
while ($true) {
    $started = Get-Date
    Write-ServiceLog "start: $Atrox $($Arguments -join ' ')"
    $process = Start-Process -FilePath $Atrox -ArgumentList $Arguments -NoNewWindow -PassThru -Wait
    $code = $process.ExitCode
    $ran = ((Get-Date) - $started).TotalSeconds
    Write-ServiceLog "exit $code after $([int]$ran)s"
    if ($code -eq $StoppedByUser) {
        Write-ServiceLog 'stopped on request; not starting again'
        break
    }
    if ($ran -ge $HealthyAfterSeconds) {
        $delay = $MinDelaySeconds
    }
    Write-ServiceLog "starting again in ${delay}s"
    Start-Sleep -Seconds $delay
    $delay = [Math]::Min($delay * 2, $MaxDelaySeconds)
}
