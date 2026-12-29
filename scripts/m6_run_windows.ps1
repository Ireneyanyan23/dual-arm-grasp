# M6 one-click entry (run in your own PowerShell; WSL2 Ubuntu-22.04 required).
# Usage:
#   powershell -ExecutionPolicy Bypass -File D:\dual_arm_grasp\scripts\m6_run_windows.ps1
#   powershell -ExecutionPolicy Bypass -File ...\m6_run_windows.ps1 -Step all -Trials 20
param(
    [ValidateSet('setup','build','run','all')] [string] $Step = 'all',
    [ValidateRange(1,200)] [int] $Trials = 20,
    [string] $Distro = 'Ubuntu-22.04',
    [string] $WinRepo = 'D:\dual_arm_grasp'
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path $WinRepo)) { throw "Repo not found: $WinRepo" }
$wslRepo = ($WinRepo -replace '\\','/') -replace '^([A-Za-z]):', '/mnt/$1'
$wslRepo = $wslRepo.ToLower()

function Invoke-Wsl([string] $script) {
    Write-Host "[M6] WSL ($Distro): $script" -ForegroundColor Cyan
    & wsl.exe -d $Distro -- bash -lc $script
    if ($LASTEXITCODE -ne 0) { throw "WSL step failed (exit $LASTEXITCODE): $script" }
}

if ($Step -in @('setup','all')) {
    Invoke-Wsl "bash $wslRepo/scripts/m6_wsl_setup.sh"
}
if ($Step -in @('build','all')) {
    Invoke-Wsl "bash $wslRepo/scripts/m6_wsl_build.sh $wslRepo"
}
if ($Step -in @('run','all')) {
    Invoke-Wsl "bash $wslRepo/scripts/m6_wsl_run.sh $Trials"
}
Write-Host "[M6] Completed. Report: $WinRepo\experiments\m6_gazebo\results\M6_REPORT.md" -ForegroundColor Green
