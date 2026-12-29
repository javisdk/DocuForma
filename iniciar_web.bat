@echo off
setlocal
cd /d "%~dp0"
if not defined DOCUFORMA_PORT set DOCUFORMA_PORT=6767
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" iniciar_web.py %*
) else (
  python iniciar_web.py %*
)
