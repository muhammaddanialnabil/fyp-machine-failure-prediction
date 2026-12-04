@echo off
title FYP Live Training - Modified Random Forest
cd /d "%~dp0"
echo Setting up Python environment (first run only)...
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (echo Python not found. Install Python 3 from python.org then run this again. & pause & exit /b)
if not exist "%USERPROFILE%\fyp_live_venv\Scripts\python.exe" %PY% -m venv "%USERPROFILE%\fyp_live_venv"
set VPY=%USERPROFILE%\fyp_live_venv\Scripts\python.exe
"%VPY%" -m pip install --disable-pip-version-check -q numpy pandas scikit-learn joblib scipy imbalanced-learn streamlit matplotlib
"%VPY%" -m fyp_pdm.live_train
echo.
echo Training finished. You can close this window.
pause
