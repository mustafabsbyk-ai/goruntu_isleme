@echo off
rem En iyi kare seçimi: çift tıklayınca kurar (gerekirse) ve arayüzü açar.
rem   baslat.bat        -> yalnızca bu bilgisayar
rem   baslat.bat --ag   -> aynı Wi-Fideki telefondan da yükleme
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

rem 1) Hazır bir sanal ortam varsa onu kullan
if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
  goto calistir
)

rem 2) Sistem Pythonu gerekli paketlere sahipse onu kullan
set "SYS="
where py >nul 2>nul && set "SYS=py -3"
if not defined SYS where python >nul 2>nul && set "SYS=python"
if not defined SYS (
  echo Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.12 veya ustunu kurun
  echo ve kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
  pause
  exit /b 1
)
%SYS% -c "import cv2, numpy, flask, mediapipe" >nul 2>nul && (
  set "PY=%SYS%"
  goto calistir
)

rem 3) Yoksa proje klasöründe sanal ortam kur (ilk seferde internet gerekir, birkaç dakika sürer)
echo Gerekli paketler kuruluyor (.venv)...
%SYS% -m venv .venv || goto hata
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto hata
set "PY=.venv\Scripts\python.exe"

:calistir
%PY% scripts\kontrol.py
if errorlevel 1 (
  echo.
  echo Denetimde sorun var; yukaridaki SORUN satirlarina bakin. Yine de arayuz aciliyor.
)
%PY% app.py --tarayici %*
pause
exit /b 0

:hata
echo Kurulum basarisiz. Internet baglantisini ve Python surumunu (3.12 veya ustu gerekir) kontrol edin.
pause
exit /b 1
