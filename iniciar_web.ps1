$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not $env:DOCUFORMA_PORT) { $env:DOCUFORMA_PORT = '6767' }
$Python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path $Python)) { $Python = (Get-Command python -ErrorAction Stop).Source }
& $Python (Join-Path $PSScriptRoot 'iniciar_web.py') @args
exit $LASTEXITCODE
