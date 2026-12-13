"""
PAGE: Real Weather Simulation
Lets the user pick a real city and a real past date, fetches the ACTUAL
recorded weather for that day from the Open-Meteo API (free, no key needed),
and runs the trained DRL controller (plus baselines) against that real data
instead of the synthetic sine-wave weather model used elsewhere in this
project. Requires an internet connection when you click "Fetch & Run".
"""

import os
import sys
from datetime import date, timedelta
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import PPO, MODEL_DIR, BUILDING
from ppo_numpy import PPOAgent
from environment import BuildingEnv
from baseline_controllers import ThermostatController, ScheduledController
from sim_runner import run_drl_policy, run_baseline_policy, summarize
from weather_api import get_real_weather_series

st.set_page_config(page_title="Real Weather Simulation", page_icon="🌦️", layout="wide")
st.title("🌦️ Real Weather Simulation")
st.markdown(
    "Every other page in this dashboard uses a **synthetic** sine-wave weather "
    "model. This page instead fetches the **actual recorded weather** for a "
    "real city and date (via the free [Open-Meteo](https://open-meteo.com) API, "
    "no key required) and runs the trained controller against it."
)
st.info(
    "🌐 This page needs internet access — it makes a live API call when you "
    "click 'Fetch & Run'. Everything else in this project works fully offline.",
    icon="🌐",
)

model_path = os.path.join(MODEL_DIR, "ppo_hvac_agent.npz")
if not os.path.exists(model_path):
    st.error("No trained model found. Run `python train.py` in your terminal first, then refresh this page.")
    st.stop()

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
with st.form("weather_form"):
    c1, c2, c3 = st.columns([2, 1.3, 1])
    with c1:
        city_name = st.text_input("City", value="Bengaluru", placeholder="e.g. Bengaluru, London, Tokyo")
    with c2:
        default_date = date.today() - timedelta(days=7)
        picked_date = st.date_input(
            "Date (must be in the past)",
            value=default_date,
            max_value=date.today() - timedelta(days=1),
            min_value=date(1940, 1, 1),
        )
    with c3:
        st.write("")
        st.write("")
        submitted = st.form_submit_button("🌦️ Fetch & Run", type="primary", use_container_width=True)

st.caption(
    "Tip: pick a date at least a few days in the past for the most reliable data. "
    "Very recent dates sometimes have incomplete records."
)

if submitted:
    date_str = picked_date.strftime("%Y-%m-%d")
    with st.spinner(f"Looking up '{city_name}' and fetching weather for {date_str}..."):
        try:
            temp_series, humidity_series, location_label, location_info = get_real_weather_series(
                city_name, date_str, BUILDING["episode_length"]
            )
            st.session_state["weather_error"] = None
            st.session_state["weather_data"] = {
                "temp_series": temp_series,
                "humidity_series": humidity_series,
                "location_label": location_label,
                "location_info": location_info,
                "date_str": date_str,
            }
        except Exception as e:
            st.session_state["weather_error"] = str(e)
            st.session_state["weather_data"] = None

if st.session_state.get("weather_error"):
    st.error(f"⚠️ {st.session_state['weather_error']}")

if not st.session_state.get("weather_data"):
    st.stop()

wd = st.session_state["weather_data"]
st.success(f"✅ Using real recorded weather for **{wd['location_label']}**")

loc = wd["location_info"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Location", loc["name"])
c2.metric("Latitude / Longitude", f"{loc['latitude']:.2f}, {loc['longitude']:.2f}")
c3.metric("Recorded High", f"{wd['temp_series'].max():.1f} °C")
c4.metric("Recorded Low", f"{wd['temp_series'].min():.1f} °C")

st.divider()

# ---------------------------------------------------------------------------
# Run DRL + baselines against this real weather
# ---------------------------------------------------------------------------
run_baselines = st.checkbox("Also compare against rule-based baselines under this real weather", value=True)

with st.spinner("Running simulation..."):
    dummy_env = BuildingEnv(cfg=BUILDING)
    agent = PPOAgent(obs_dim=dummy_env.obs_dim, cfg=PPO, seed=0)
    agent.load(model_path)

    drl_env = BuildingEnv(
        cfg=BUILDING, seed=123,
        outdoor_temp_series=wd["temp_series"],
        humidity_series=wd["humidity_series"],
        weather_source=wd["location_label"],
    )
    df_drl = run_drl_policy(agent, deterministic=True, env=drl_env)
    df_drl["controller"] = "DRL + Policy Audit"

    all_dfs = [df_drl]
    if run_baselines:
        thermo_env = BuildingEnv(
            cfg=BUILDING, seed=123,
            outdoor_temp_series=wd["temp_series"], humidity_series=wd["humidity_series"],
        )
        df_thermo = run_baseline_policy(ThermostatController(), env=thermo_env)
        all_dfs.append(df_thermo)

        sched_env = BuildingEnv(
            cfg=BUILDING, seed=123,
            outdoor_temp_series=wd["temp_series"], humidity_series=wd["humidity_series"],
        )
        df_sched = run_baseline_policy(ScheduledController(), env=sched_env)
        all_dfs.append(df_sched)

combined = pd.concat(all_dfs, ignore_index=True)

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
s = summarize(df_drl)
st.subheader(f"DRL + Policy Audit performance on {wd['date_str']} real weather")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Energy", f"{s['total_energy_kwh']:.1f} kWh")
m2.metric("Total Cost", f"${s['total_cost']:.2f}")
m3.metric("Comfort Violation", f"{s['total_comfort_violation']:.1f} °·steps")
m4.metric("Time Comfortable", f"{s['pct_time_comfortable']:.0f}%")
m5.metric("Actions Overridden (Risky)", f"{s['pct_risky']:.1f}%")

st.divider()

# ---------------------------------------------------------------------------
# Chart: real outdoor temp + indoor response for each controller
# ---------------------------------------------------------------------------
st.subheader("Indoor Temperature Response to Real Weather")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df_drl["t"], y=df_drl["outdoor_temp"], name=f"Real Outdoor Temp ({loc['name']})",
    line=dict(color="gray", width=2, dash="dot"),
))
color_map = {"DRL + Policy Audit": "#2ca02c", "Rule-Based Thermostat": "#7f7f7f",
             "Scheduled Thermostat (BMS-style)": "#ff7f0e"}
for controller, sub in combined.groupby("controller"):
    fig.add_trace(go.Scatter(
        x=sub["t"], y=sub["indoor_temp"], name=controller,
        line=dict(width=3 if "DRL" in controller else 2, color=color_map.get(controller)),
    ))
fig.add_hline(y=BUILDING["comfort_min"], line_dash="dot", line_color="green")
fig.add_hline(y=BUILDING["comfort_max"], line_dash="dot", line_color="green")
fig.update_layout(height=500, xaxis_title="Step (15-min intervals)", yaxis_title="Temperature (°C)",
                   hovermode="x unified", legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)

if run_baselines:
    st.subheader("Cost Comparison Under Real Weather")
    summary_rows = []
    for controller, sub in combined.groupby("controller"):
        s2 = summarize(sub)
        summary_rows.append({"Controller": controller, "Energy (kWh)": s2["total_energy_kwh"],
                              "Cost ($)": s2["total_cost"], "Comfort Violation": s2["total_comfort_violation"]})
    summary_df = pd.DataFrame(summary_rows).sort_values("Cost ($)")
    colors = ["#2ca02c" if "DRL" in c else "#7f7f7f" for c in summary_df["Controller"]]
    fig_bar = go.Figure(go.Bar(x=summary_df["Controller"], y=summary_df["Cost ($)"],
                                 marker_color=colors, text=summary_df["Cost ($)"].round(2),
                                 textposition="outside"))
    fig_bar.update_layout(height=400, yaxis_title="Total Energy Cost ($)")
    st.plotly_chart(fig_bar, use_container_width=True)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

st.divider()
with st.expander("View raw simulation data"):
    st.dataframe(combined, use_container_width=True)
    st.download_button("⬇️ Download this run as CSV", combined.to_csv(index=False).encode(),
                        f"real_weather_{wd['date_str']}.csv", "text/csv")

st.caption(
    "Note: occupancy and electricity pricing are still simulated (no universal "
    "public API exists for either), so only outdoor temperature and humidity "
    "come from real recorded data on this page."
)
