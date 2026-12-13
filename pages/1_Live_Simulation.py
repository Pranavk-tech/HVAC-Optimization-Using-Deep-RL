"""
PAGE: Live Simulation
Run the trained agent on a fresh simulated day, with interactive controls
(seed, comfort band) and a step-by-step / full-day view of every block in
the closed loop firing in real time.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import PPO, MODEL_DIR, BUILDING
from ppo_numpy import PPOAgent
from environment import BuildingEnv
from sim_runner import run_drl_policy, summarize

st.set_page_config(page_title="Live Simulation", page_icon="▶️", layout="wide")
st.title("▶️ Live Simulation")
st.markdown(
    "Run the trained DRL controller through a full simulated day and watch "
    "every stage of the closed loop: sensor readings → proposed action → "
    "policy audit decision → executed HVAC action → measured outcome."
)

model_path = os.path.join(MODEL_DIR, "ppo_hvac_agent.npz")
if not os.path.exists(model_path):
    st.error("No trained model found. Run `python train.py` in your terminal first, then refresh this page.")
    st.stop()

# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Simulation Controls")
    seed = st.number_input("Random seed (weather/occupancy realization)", value=123, step=1)
    deterministic = st.toggle("Deterministic policy (no exploration noise)", value=True)
    comfort_min = st.slider("Comfort band — min (°C)", 16.0, 24.0, BUILDING["comfort_min"], 0.5)
    comfort_max = st.slider("Comfort band — max (°C)", 22.0, 30.0, BUILDING["comfort_max"], 0.5)
    run_btn = st.button("🔄 Run Simulation", type="primary", use_container_width=True)

if "sim_df" not in st.session_state or run_btn:
    cfg = dict(BUILDING)
    cfg["comfort_min"] = comfort_min
    cfg["comfort_max"] = comfort_max
    cfg["comfort_center"] = (comfort_min + comfort_max) / 2

    dummy_env = BuildingEnv(cfg=cfg)
    agent = PPOAgent(obs_dim=dummy_env.obs_dim, cfg=PPO, seed=0)
    agent.load(model_path)

    with st.spinner("Running closed-loop simulation..."):
        df = run_drl_policy(agent, seed=int(seed), cfg_building=cfg, deterministic=deterministic)
    st.session_state["sim_df"] = df
    st.session_state["sim_cfg"] = cfg

df = st.session_state["sim_df"]
cfg = st.session_state["sim_cfg"]

# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------
s = summarize(df)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Energy", f"{s['total_energy_kwh']:.1f} kWh")
c2.metric("Total Cost", f"${s['total_cost']:.2f}")
c3.metric("Comfort Violation", f"{s['total_comfort_violation']:.1f} °·steps")
c4.metric("Time Comfortable", f"{s['pct_time_comfortable']:.0f}%")
c5.metric("Actions Overridden (Risky)", f"{s['pct_risky']:.1f}%")

st.divider()

# ---------------------------------------------------------------------------
# Main chart: temperature + action + cost, stacked
# ---------------------------------------------------------------------------
color_map = {"GOOD": "#2ca02c", "WASTEFUL": "#ff7f0e", "RISKY": "#d62728"}

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    row_heights=[0.4, 0.3, 0.3],
    vertical_spacing=0.06,
    subplot_titles=(
        "Indoor vs Outdoor Temperature",
        "Final HVAC Action (colored by Policy Audit decision)",
        "Cumulative Energy Cost",
    ),
)

fig.add_trace(go.Scatter(x=df["t"], y=df["indoor_temp"], name="Indoor Temp",
                          line=dict(color="#1f77b4", width=3)), row=1, col=1)
fig.add_trace(go.Scatter(x=df["t"], y=df["outdoor_temp"], name="Outdoor Temp",
                          line=dict(color="gray", width=2, dash="dash")), row=1, col=1)
fig.add_hline(y=cfg["comfort_min"], line_dash="dot", line_color="green", row=1, col=1)
fig.add_hline(y=cfg["comfort_max"], line_dash="dot", line_color="green", row=1, col=1)

bar_colors = [color_map.get(lbl, "gray") for lbl in df["audit_label"]]
fig.add_trace(go.Bar(x=df["t"], y=df["final_action"], marker_color=bar_colors,
                      name="Final Action", showlegend=False), row=2, col=1)

cum_cost = df["energy_cost"].cumsum()
fig.add_trace(go.Scatter(x=df["t"], y=cum_cost, name="Cumulative Cost",
                          line=dict(color="#9467bd", width=3), fill="tozeroy"), row=3, col=1)

fig.update_layout(height=800, hovermode="x unified", legend=dict(orientation="h", y=1.08))
fig.update_yaxes(title_text="°C", row=1, col=1)
fig.update_yaxes(title_text="Action (-1 cool .. +1 heat)", row=2, col=1)
fig.update_yaxes(title_text="$", row=3, col=1)
fig.update_xaxes(title_text="Step (15-min intervals)", row=3, col=1)

st.plotly_chart(fig, use_container_width=True)

# legend for audit colors (plotly bar doesn't group nicely by color)
lg1, lg2, lg3 = st.columns(3)
lg1.markdown("🟢 **GOOD** — action kept as proposed")
lg2.markdown("🟠 **WASTEFUL** — action corrected (scaled down)")
lg3.markdown("🔴 **RISKY** — action overridden with safe fallback")

st.divider()

# ---------------------------------------------------------------------------
# Step-by-step inspector
# ---------------------------------------------------------------------------
st.subheader("Step-by-Step Inspector")
st.markdown("Scrub through the day to see exactly what the controller and auditor did at each 15-minute step.")

t_selected = st.slider("Step", 0, len(df) - 1, 0)
row = df.iloc[t_selected]

i1, i2, i3 = st.columns(3)
with i1:
    st.markdown("**📊 Sensor Data**")
    st.write(f"Indoor Temp: `{row['indoor_temp']:.2f} °C`")
    st.write(f"Outdoor Temp: `{row['outdoor_temp']:.2f} °C`")
    st.write(f"Occupancy: `{row['occupancy']*100:.0f}%`")
    st.write(f"Energy Price: `${row['price']:.2f}/kWh`")

with i2:
    st.markdown("**🧠 DRL Controller → 🔍 Policy Audit**")
    st.write(f"Raw proposed action: `{row['raw_action']:.3f}`")
    label = row["audit_label"]
    emoji = {"GOOD": "✅", "WASTEFUL": "🟠", "RISKY": "🔴"}.get(label, "")
    st.write(f"Audit label: **{emoji} {label}**")
    st.write(f"Decision: `{row['audit_decision']}`")
    st.write(f"Final action applied: `{row['final_action']:.3f}`")

with i3:
    st.markdown("**⚡ Energy + Comfort Outcome**")
    st.write(f"Energy used: `{row['energy_kwh']:.3f} kWh`")
    st.write(f"Cost this step: `${row['energy_cost']:.3f}`")
    st.write(f"Comfort violation: `{row['comfort_violation']:.3f} °C`")
    st.write(f"Reward: `{row['reward']:.2f}`")

with st.expander("View raw data table"):
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "⬇️ Download this simulation as CSV",
        df.to_csv(index=False).encode(),
        "simulation_run.csv",
        "text/csv",
    )
