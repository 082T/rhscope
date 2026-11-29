# Create a fresh venv in this folder and install rhscope from PyPI.
#
# Mirrors what a new user on Windows runs. After this finishes, activate
# with: . .\.venv\Scripts\Activate.ps1

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

if (Test-Path .venv) {
    Write-Host "Removing existing .venv..."
    Remove-Item -Recurse -Force .venv
}

Write-Host "Creating .venv..."
python -m venv .venv

Write-Host "Upgrading pip..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "Installing rhscope from PyPI (pulls torch + transformers; a few minutes on first run)..."
& .\.venv\Scripts\python.exe -m pip install rhscope

Write-Host ""
Write-Host "Done. Activate with:  . .\.venv\Scripts\Activate.ps1"
Write-Host "Then try:             python 01_baselines.py"
