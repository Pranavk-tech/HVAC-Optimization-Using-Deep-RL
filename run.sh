#!/bin/bash
# One-click setup + run for Mac/Linux.
# Run from a terminal: bash run.sh   (or ./run.sh after chmod +x run.sh)

set -e
echo "============================================"
echo " DRL HVAC Control - Setup and Launch"
echo "============================================"

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "Installing dependencies..."
pip install -r requirements.txt -q

if [ ! -f "models/ppo_hvac_agent.npz" ]; then
    echo "Training the DRL agent for the first time - this takes about 10 seconds..."
    python train.py
fi

if [ ! -f "logs/comparison_summary.csv" ]; then
    echo "Running DRL vs baseline comparison..."
    python compare_controllers.py
fi

echo ""
echo "============================================"
echo " Launching Streamlit dashboard..."
echo " Your browser should open automatically."
echo " Press CTRL+C in this terminal to stop it."
echo "============================================"
streamlit run app.py
