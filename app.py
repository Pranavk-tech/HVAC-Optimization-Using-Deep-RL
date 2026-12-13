"""
STREAMLIT DASHBOARD — main entry point.

Run with:
    streamlit run app.py

This is the home page of a multi-page dashboard that presents the entire
DRL + Policy Audit HVAC system visually: live simulation, training curves,
the policy audit decision logic, and a head-to-head comparison against
conventional rule-based building controllers.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from config import PPO, MODEL_DIR, LOG_DIR, BUILDING

st.set_page_config(
    page_title="DRL HVAC Control + Policy Audit",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2c5282 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
    }
    .block-container {padding-top: 2rem;}
    h1, h2, h3 { font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 18px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏢 DRL-Based HVAC Control with Policy Audit")
st.markdown(
    "##### A closed-loop reinforcement learning system for building energy "
    "management, with a safety/efficiency audit layer between the AI controller "
    "and real-world HVAC execution."
)

st.divider()

# ---------------------------------------------------------------------------
# System architecture diagram (matches the original block diagram)
# ---------------------------------------------------------------------------
st.subheader("System Architecture")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
```mermaid
flowchart TD
    A[🏢 BUILDING<br/>Real building / simulation] --> B[📊 SENSOR DATA<br/>Temp · Occupancy · Humidity · Weather · Price]
    B --> C[🧠 DRL CONTROLLER<br/>PPO Agent]
    C --> D[❄️ HVAC ACTION<br/>Proposed setpoint / fan speed]
    D --> E{POLICY AUDIT<br/>Good / Wasteful / Risky?}
    E -->|GOOD| F1[✅ KEEP]
    E -->|WASTEFUL| F2[⚙️ CORRECT]
    E -->|RISKY| F3[⚠️ OVERRIDE]
    F1 --> G[❄️ HVAC Executes Final Action]
    F2 --> G
    F3 --> G
    G --> H[⚡ ENERGY + COMFORT<br/>Measured outcomes]
    H --> I[💾 FEEDBACK<br/>State · Action · Result · Label]
    I --> C
    G --> A
```
    """)

with col2:
    st.info(
        "**Why the Policy Audit matters:** raw RL policies can behave "
        "unpredictably, especially early in training or in unseen conditions. "
        "The audit layer acts as a safety net — approving good actions, "
        "correcting wasteful ones, and overriding risky ones with a safe "
        "fallback — while every decision is logged as feedback that (in a "
        "full deployment) would inform further policy refinement."
    )
    st.success(
        "**Use the sidebar** to navigate between pages: Live Simulation, "
        "Training Analytics, Policy Audit Explorer, and DRL vs Baseline "
        "Comparison."
    )

st.divider()

# ---------------------------------------------------------------------------
# Quick status / key numbers pulled from whatever has been run so far
# ---------------------------------------------------------------------------
st.subheader("Project Status")

model_path = os.path.join(MODEL_DIR, "ppo_hvac_agent.npz")
history_path = os.path.join(LOG_DIR, "training_history.csv")
comparison_path = os.path.join(LOG_DIR, "comparison_summary.csv")

c1, c2, c3, c4 = st.columns(4)

with c1:
    trained = os.path.exists(model_path)
    st.metric("Trained Model", "✅ Ready" if trained else "❌ Not trained yet")
    if not trained:
        st.caption("Run `python train.py` first")

with c2:
    if os.path.exists(history_path):
        hist = pd.read_csv(history_path)
        last = hist.iloc[-1]
        st.metric("Final Training Reward", f"{last['mean_episode_reward']:.1f}")
    else:
        st.metric("Final Training Reward", "—")

with c3:
    if os.path.exists(history_path):
        st.metric("Actions Approved (GOOD)", f"{last['pct_good']*100:.1f}%")
    else:
        st.metric("Actions Approved (GOOD)", "—")

with c4:
    if os.path.exists(comparison_path):
        comp = pd.read_csv(comparison_path)
        drl_cost = comp[comp["controller"] == "DRL + Policy Audit"]["total_cost"].mean()
        base_cost = comp[comp["controller"] != "DRL + Policy Audit"]["total_cost"].mean()
        savings = (1 - drl_cost / base_cost) * 100 if base_cost else 0
        st.metric("Avg. Cost Savings vs Baselines", f"{savings:.0f}%")
    else:
        st.metric("Avg. Cost Savings vs Baselines", "—")

if not os.path.exists(model_path):
    st.warning(
        "No trained model detected yet. Open a terminal in this project folder "
        "and run:\n\n"
        "```bash\npython train.py\npython compare_controllers.py\n```\n"
        "then refresh this page."
    )
elif not os.path.exists(comparison_path):
    st.info(
        "Model is trained but no comparison data found. Run "
        "`python compare_controllers.py` in your terminal, then refresh."
    )
else:
    st.success("All components ready. Explore the pages in the sidebar →")

st.divider()
st.caption(
    "Built with a from-scratch NumPy PPO implementation (no PyTorch/Stable-Baselines3 "
    "required), a physics-based single-zone building thermal simulation, and a "
    "rule-based policy-audit safety layer."
)
