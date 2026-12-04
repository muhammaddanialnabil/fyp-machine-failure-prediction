@echo off
title FYP Tests
cd /d "%~dp0"
set VPY=%USERPROFILE%\fyp_live_venv\Scripts\python.exe
"%VPY%" -m pip install --disable-pip-version-check -q pytest
"%VPY%" -m pytest -v
pause
