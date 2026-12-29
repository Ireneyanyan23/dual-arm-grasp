# M6 one-click entry (run in your own PowerShell; WSL2 Ubuntu-22.04 required).
# Usage:
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step all -Trials 20
# Or, inside an existing PowerShell window:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
#   & D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step all -Trials 20
param(
    [ValidateSet('setup','build','run','all')] [string] $Step = 'all',
    [ValidateRange(1,200)] [int] $Trials = 20,
    [string] $Distro = 'Ubuntu-22.04',
    [string] $WinRepo = 'D:\dual_arm_grasp',
    [switch] $InstallDistro
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path $WinRepo)) { throw "Repo not found: $WinRepo" }
$wslRepo = ($WinRepo -replace '\\','/') -replace '^([A-Za-z]):', '/mnt/$1'
$wslRepo = $wslRepo.ToLower()

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw 'wsl.exe not found. Enable WSL2 first: dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart ; dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart'
}

# wsl.exe outputs UTF-16LE with embedded NULs in Windows PowerShell 5.1; strip them.
$distroList = @((& wsl.exe --list --quiet) -replace "`0", '' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$hasDistro = $distroList -contains $Distro

if (-not $hasDistro) {
    Write-Host "[M6] WSL distro '$Distro' is NOT installed. Detected: $($distroList -join ', ')" -ForegroundColor Yellow
    if ($InstallDistro) {
        Write-Host "[M6] Installing '$Distro' (may require administrator privileges and a reboot)..." -ForegroundColor Cyan
        & wsl.exe --install -d $Distro
        if ($LASTEXITCODE -ne 0) { throw "wsl --install -d $Distro failed (exit $LASTEXITCODE)" }
        Write-Host '[M6] After reboot, open Ubuntu 22.04 once to create your Linux user/password, then re-run this script.' -ForegroundColor Green
        return
    }
    throw "Install it first in an elevated PowerShell: wsl --install -d $Distro ; then reboot, launch '$Distro' once to set the Linux username/password, and re-run with -Step all. Or pass -InstallDistro to this script."
}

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
