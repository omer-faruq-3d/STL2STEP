@echo off
rem Komut satiri kullanimi:  stl2step-cli.bat parca.stl [-o cikti.step] [--tol 0.01] [--no-merge] [--gap 0.05]
setlocal EnableExtensions
set "HERE=%~dp0"
if not exist "%HERE%.venv\Scripts\python.exe" (
  echo Once kur.bat calistirilmali.
  exit /b 1
)
set "PYTHONPATH=%HERE%"
"%HERE%.venv\Scripts\python.exe" -m stl2step %*
