@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Ilk calistirma: gerekli kutuphaneler kurulacak.
  call "%~dp0kur.bat"
  if not exist ".venv\Scripts\python.exe" exit /b 1
)
rem Pencereyi ac; bir STL dosyasi surukleyip birakildiysa onceden doldur.
if "%~1"=="" (
  start "" ".venv\Scripts\pythonw.exe" -m stl2step --gui
) else (
  start "" ".venv\Scripts\pythonw.exe" -m stl2step --gui "%~1"
)
