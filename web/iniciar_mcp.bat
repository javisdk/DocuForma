@echo off
setlocal
cd /d "%~dp0\.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" iniciar_mcp.py %*
) else (
  python iniciar_mcp.py %*
)
