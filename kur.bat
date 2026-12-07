@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title STL2STEP kurulum

echo.
echo  STL2STEP kurulumu
echo  -----------------
echo  Bu betik bu klasorun icine ".venv" adli ayri bir Python ortami kurar ve
echo  gereken kutuphaneleri (numpy, OpenCascade [cadquery-ocp]) yukler.
echo  Sistemdeki Python paketlerine dokunmaz. Yaklasik 600 MB indirir.
echo.

rem --- 0) Klasor yolu cok uzunsa OpenCascade DLL'leri yuklenemez (Windows 260 karakter siniri) ---
set "HERE=%~dp0"
if not "%HERE:~90,1%"=="" (
  echo  UYARI: Bu klasorun yolu cok uzun:
  echo    %HERE%
  echo  Kurulum bitse bile program acilmayabilir. Klasoru kisa bir yola tasiyin,
  echo  ornegin C:\STL2STEP, ve kur.bat'i orada calistirin.
  echo.
)

rem --- 1) Python bul -----------------------------------------------------------
set "PY="
py -3 -c "import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if defined PY goto :havepy
python -c "import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY goto :havepy

echo  Python 3.10 veya ustu bulunamadi.
where winget >nul 2>nul
if errorlevel 1 goto :nowinget
set "ANS="
set /p "ANS= Python 3.12 winget ile simdi kurulsun mu? [E/H] "
if /i not "%ANS%"=="E" goto :fail
winget install -e --id Python.Python.3.12 --scope user
if errorlevel 1 goto :fail
echo.
echo  Python kuruldu. PATH'in guncellenmesi icin bu pencereyi kapatip kur.bat'i yeniden calistirin.
pause
exit /b 0

:nowinget
echo  Lutfen https://www.python.org/downloads/ adresinden Python 3.12 kurun
echo  (kurulumda "Add python.exe to PATH" kutusunu isaretleyin) ve bu betigi yeniden calistirin.
goto :fail

:havepy
echo  Python bulundu: %PY%

rem --- 2) Sanal ortam ----------------------------------------------------------
if exist ".venv\Scripts\python.exe" goto :havevenv
echo  Sanal ortam olusturuluyor...
%PY% -m venv .venv
if errorlevel 1 goto :fail

:havevenv
rem --- 3) Kutuphaneler ---------------------------------------------------------
echo  Kutuphaneler yukleniyor (ilk seferde birkac dakika surebilir)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :fail

rem --- 4) Deneme ---------------------------------------------------------------
".venv\Scripts\python.exe" -c "import numpy, OCP, stl2step; print(' Kurulum tamam. STL2STEP surumu', stl2step.__version__)"
if errorlevel 1 goto :fail
echo.
echo  Calistirmak icin STL2STEP.bat dosyasina cift tiklayin
echo  ya da bir STL dosyasini STL2STEP.bat uzerine surukleyip birakin.
echo.
pause
exit /b 0

:fail
echo.
echo  Kurulum tamamlanamadi. Yukaridaki mesaji kontrol edin.
pause
exit /b 1
