# Start the StarPulse demo app, then open http://127.0.0.1:8000 in a browser.
#   .\scripts\run_app.ps1            (port 8000)
#   .\scripts\run_app.ps1 -Port 8010
param([int]$Port = 8000)

$root = Split-Path -Parent $PSScriptRoot
$python = "C:\Users\danie\.venvs\starpulse\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

Set-Location $root
Write-Host "StarPulse demo: http://127.0.0.1:$Port  (Ctrl+C to stop)"
& $python -m uvicorn app.server:app --port $Port
