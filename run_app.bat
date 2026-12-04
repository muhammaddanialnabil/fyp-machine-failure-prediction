@echo off
title FYP App - Machine Failure Prediction
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (echo Python not found. Install Python 3 from python.org then run this again. & pause & exit /b)
if not exist "%USERPROFILE%\fyp_live_venv\Scripts\python.exe" %PY% -m venv "%USERPROFILE%\fyp_live_venv"
set VPY=%USERPROFILE%\fyp_live_venv\Scripts\python.exe
echo Checking packages...
"%VPY%" -m pip install --disable-pip-version-check -q numpy pandas scikit-learn joblib scipy imbalanced-learn streamlit matplotlib jinja2
if not exist "results\model\deploy_model.joblib" (echo Training the deployment model on this laptop first... & "%VPY%" -m fyp_pdm.live_train)
echo Starting the app. Your browser will open at http://localhost:8501  (close this window to stop the app)
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8501"
"%VPY%" -m streamlit run app\streamlit_app.py --server.headless true --browser.gatherUsageStats false
pause
