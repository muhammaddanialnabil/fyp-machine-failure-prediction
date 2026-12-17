@echo off
REM ==================================================================
REM  FYP1 class-imbalance study - one batch file, three scenarios
REM    S1 Imbalanced (no balancing)
REM    S2 Random undersampling to 50:50
REM    S3 SMOTE oversampling to 50:50
REM  Trains 8 baseline models + the tuned Random Forest in each scenario
REM  on 5 random splits, then draws all figures.
REM  Run time: about 15 minutes on a 4-core laptop.
REM ==================================================================
cd /d "%~dp0"
set PY=python
if exist "%USERPROFILE%\fyp_live_venv\Scripts\python.exe" set PY="%USERPROFILE%\fyp_live_venv\Scripts\python.exe"
echo Using %PY%
%PY% -m pip install -q scikit-learn imbalanced-learn pandas matplotlib joblib
echo.
echo [1/3] Training all models in the three scenarios ...
%PY% -m fyp_pdm.imbalance_study || goto :error
echo.
echo [2/3] Drawing result figures ...
%PY% -m fyp_pdm.imbalance_figures || goto :error
echo.
echo [3/3] Drawing the web app wireframe ...
%PY% -m fyp_pdm.wireframe || goto :error
echo.
echo Done. Tables: results\imbalance\   Figures: results\figures\imb_*.png
pause
exit /b 0
:error
echo A step failed - see the message above.
pause
exit /b 1
