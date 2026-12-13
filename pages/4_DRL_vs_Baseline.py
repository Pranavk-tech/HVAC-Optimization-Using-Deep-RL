"""
PAGE: DRL vs Baseline Comparison
Head-to-head comparison between the trained DRL+Audit controller and two
conventional rule-based controllers (a simple thermostat, and a scheduled
BMS-style controller), averaged across many simulated days. This is the
strongest evidence for "why this project matters" — it shows the AI system
isn't just functioning, it's measurably better than how buildings are
typically controlled today.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from config import PPO, MODEL_DIR, LOG_DIR

st.set_page_config(page_title="DRL vs Baseline", page_icon="⚔️", layout="wide")
st.title("⚔️ DRL + Policy Audit vs. Conventional Control")
st.markdown(
    "How does the trained DRL controller compare to how buildings are "
    "typically controlled today? Two baselines are included: a simple "
    "on/off **thermostat**, and a **scheduled BMS-style** controller that "
    "widens the comfort band outside office hours (a common real-world "
    "energy-saving tactic)."
)

summary_path = os.path.join(LOG_DIR, "comparison_summary.csv")
timeseries_path = os.path.join(LOG_DIR, "comparison_timeseries.csv")

if not os.path.exists(summary_path):
    st.error(
        "No comparison data found. Run `python compare_controllers.py` in "
        "your terminal first, then refresh this page."
    )
    n_days = st.slider("Days to simulate when you run it", 5, 30, 10)
    st.code(f"python compare_controllers.py", language="bash")
    st.stop()

summary = pd.read_csv(summary_path)
timeseries = pd.read_csv(timeseries_path)

n_days = summary["day"].nunique()
st.caption(f"Results averaged across {n_days} simulated days (different weather/occupancy each day).")

st.divider()

# ---------------------------------------------------------------------------
# Headline comparison metrics
# ---------------------------------------------------------------------------
agg = summary.groupby("controller").agg(
    avg_energy=("total_energy_kwh", "mean"),
    avg_cost=("total_cost", "mean"),
    avg_violation=("total_comfort_violation", "mean"),
    avg_comfortable_pct=("pct_time_comfortable", "mean"),
).reset_index()

drl_name = "DRL + Policy Audit"
drl_row = agg[agg["controller"] == drl_name].iloc[0]
other = agg[agg["controller"] != drl_name]

st.subheader("Headline Results")
c1, c2, c3 = st.columns(3)
for col, (_, base_row) in zip([c1, c2], other.iterrows()):
    energy_savings = (1 - drl_row["avg_energy"] / base_row["avg_energy"]) * 100
    comfort_improve = (1 - drl_row["avg_violation"] / max(base_row["avg_violation"], 1e-6)) * 100
    col.markdown(f"**vs. {base_row['controller']}**")
    col.metric("Energy Savings", f"{energy_savings:.0f}%")
    col.metric("Comfort Violation Reduction", f"{comfort_improve:.0f}%")

c3.markdown("**DRL + Policy Audit**")
c3.metric("Avg Daily Cost", f"${drl_row['avg_cost']:.2f}")
c3.metric("Time Comfortable", f"{drl_row['avg_comfortable_pct']:.0f}%")

st.divider()

# ---------------------------------------------------------------------------
# Bar comparison chart
# ---------------------------------------------------------------------------
st.subheader("Average Daily Performance by Controller")

metric_choice = st.radio(
    "Metric",
    ["Energy Cost ($)", "Energy Used (kWh)", "Comfort Violation (°·steps)", "Time Comfortable (%)"],
    horizontal=True,
)
metric_map = {
    "Energy Cost ($)": "avg_cost",
    "Energy Used (kWh)": "avg_energy",
    "Comfort Violation (°·steps)": "avg_violation",
    "Time Comfortable (%)": "avg_comfortable_pct",
}
col_key = metric_map[metric_choice]

color_seq = ["#2ca02c" if c == drl_name else "#7f7f7f" for c in agg["controller"]]
fig_bar = go.Figure(go.Bar(
    x=agg["controller"], y=agg[col_key],
    marker_color=color_seq,
    text=agg[col_key].round(2), textposition="outside",
))
fig_bar.update_layout(height=450, yaxis_title=metric_choice, xaxis_title="")
st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Day-by-day consistency
# ---------------------------------------------------------------------------
st.subheader("Consistency Across Days")
st.markdown("Box plot showing variability of daily cost across all simulated days — tighter boxes mean more predictable performance.")

fig_box = px.box(summary, x="controller", y="total_cost", color="controller",
                   color_discrete_map={drl_name: "#2ca02c"})
fig_box.update_layout(height=450, showlegend=False, xaxis_title="", yaxis_title="Daily Energy Cost ($)")
st.plotly_chart(fig_box, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Overlay one representative day
# ---------------------------------------------------------------------------
st.subheader("Temperature Behavior — One Representative Day")
day_pick = st.selectbox("Pick a simulated day to inspect", sorted(timeseries["day"].unique()))
day_df = timeseries[timeseries["day"] == day_pick]

fig_temp = go.Figure()
for controller, sub in day_df.groupby("controller"):
    color = "#2ca02c" if controller == drl_name else None
    fig_temp.add_trace(go.Scatter(x=sub["t"], y=sub["indoor_temp"], name=controller,
                                    line=dict(width=3 if controller == drl_name else 2,
                                              color=color)))
fig_temp.add_trace(go.Scatter(x=day_df[day_df["controller"] == drl_name]["t"],
                                y=day_df[day_df["controller"] == drl_name]["outdoor_temp"],
                                name="Outdoor Temp", line=dict(color="gray", dash="dot")))
fig_temp.update_layout(height=450, xaxis_title="Step (15-min)", yaxis_title="Temperature (°C)",
                        hovermode="x unified")
st.plotly_chart(fig_temp, use_container_width=True)

st.info(
    "Notice how the DRL controller tracks the comfort band much more tightly "
    "than the rule-based controllers, which tend to overshoot (bang-bang "
    "thermostat behavior) or drift widely during the scheduled 'setback' "
    "period."
)

with st.expander("View raw comparison data"):
    st.dataframe(summary, use_container_width=True)
    st.download_button("⬇️ Download comparison summary CSV", summary.to_csv(index=False).encode(),
                        "comparison_summary.csv", "text/csv")
