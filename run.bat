@echo off
REM One-click setup + run for Windows PowerShell/cmd.
REM Double-click this file, or run it from a terminal: run.bat

echo ============================================
echo  DRL HVAC Control - Setup and Launch
echo ============================================

if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo Installing dependencies...
pip install -r requirements.txt -q

if not exist models\ppo_hvac_agent.npz (
    echo Training the DRL agent for the first time - this takes about 10 seconds...
    python train.py
)

if not exist logs\comparison_summary.csv (
    echo Running DRL vs baseline comparison...
    python compare_controllers.py
)

echo.
echo ============================================
echo  Launching Streamlit dashboard...
echo  Your browser should open automatically.
echo  Press CTRL+C in this window to stop it.
echo ============================================
streamlit run app.py
