@echo off
cd /d "%~dp0otomod"
set PY=python
where python >nul 2>nul || set PY=py
%PY% -c "import customtkinter, numpy, scipy, cv2, PIL, numba, torch, tkinter" 2>nul
if errorlevel 1 (
  echo Python or one of the required libraries is missing.
  echo Run this command, then open OtoMod again:
  echo   %PY% -m pip install -r "%~dp0requirements.txt"
  pause
  exit /b 1
)
for /f "delims=" %%i in ('%PY% -c "import sys,os;print(os.path.join(os.path.dirname(sys.executable),'pythonw.exe'))"') do set PW=%%i
start "" "%PW%" gui.py %*
