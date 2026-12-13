"""
PAGE: Policy Audit Explorer
An interactive "what-if" tool letting you manually set a building state and
proposed action, and see exactly how the Policy Audit module classifies and
handles it. Great for explaining the audit logic to someone unfamiliar with
the code — e.g. a faculty member watching a live demo.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from config import BUILDING, AUDIT, LOG_DIR
from environment import BuildingEnv
from policy_audit import PolicyAuditor

st.set_page_config(page_title="Policy Audit Explorer", page_icon="🔍", layout="wide")
st.title("🔍 Policy Audit Explorer")
st.markdown(
    "The **Policy Audit** module sits between the DRL controller's proposed "
    "action and the real HVAC system. It classifies every proposed action as "
    "**GOOD**, **WASTEFUL**, or **RISKY**, and decides whether to keep, correct, "
    "or override it. Use the controls below to test the audit logic yourself."
)

st.divider()

col_input, col_result = st.columns([1, 1.3])

with col_input:
    st.subheader("1. Set the building state")
    indoor_temp = st.slider("Current indoor temperature (°C)", 15.0, 35.0, 23.0, 0.1)
    st.caption(f"Comfort band: {BUILDING['comfort_min']}°C – {BUILDING['comfort_max']}°C")

    st.subheader("2. Propose an HVAC action")
    raw_action = st.slider(
        "Proposed action (as if from the DRL controller)",
        -1.0, 1.0, 0.0, 0.05,
        help="Negative = cooling effort, positive = heating effort, 0 = off",
    )
    st.caption("-1.0 = full cooling · 0 = off · +1.0 = full heating")

    outdoor_temp = st.slider("Outdoor temperature (°C)", 0.0, 45.0, 30.0, 0.5)

# Build a lightweight fake env state to audit against
env = BuildingEnv()
env.indoor_temp = indoor_temp
env.t = 40  # arbitrary mid-day step so occupancy/price lookups are stable

# monkey-patch outdoor temp for this what-if by overriding the lookahead call
original_predict = env.predicted_next_temp
def custom_predict(action):
    cooling_effect = action * BUILDING["hvac_cooling_gain"]
    leak = BUILDING["envelope_leak"] * (outdoor_temp - indoor_temp) / BUILDING["thermal_mass"]
    occ_gain = BUILDING["occupancy_heat_gain"] * 0.5 / BUILDING["thermal_mass"]
    return indoor_temp + leak + occ_gain + cooling_effect
env.predicted_next_temp = custom_predict

auditor = PolicyAuditor()
result = auditor.audit(env, raw_action)

with col_result:
    st.subheader("3. Audit Result")

    label_colors = {"GOOD": "🟢", "WASTEFUL": "🟠", "RISKY": "🔴"}
    st.markdown(f"### {label_colors[result.label.value]} {result.label.value}")
    st.markdown(f"**Decision:** `{result.decision.value}`")
    st.markdown(f"**Why:** {result.reason}")

    r1, r2, r3 = st.columns(3)
    r1.metric("Raw Proposed Action", f"{result.raw_action:.2f}")
    r2.metric("Predicted Next Temp", f"{result.predicted_temp:.2f} °C")
    r3.metric("Final Applied Action", f"{result.final_action:.2f}",
              delta=f"{result.final_action - result.raw_action:.2f}" if result.final_action != result.raw_action else None)

    # visual thermometer
    fig = go.Figure()
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=result.predicted_temp,
        title={"text": "Predicted Indoor Temp After Action"},
        gauge={
            "axis": {"range": [10, 40]},
            "bar": {"color": "#1f77b4"},
            "steps": [
                {"range": [10, BUILDING["comfort_min"] - AUDIT["risky_comfort_margin_c"]], "color": "#ffcccc"},
                {"range": [BUILDING["comfort_min"] - AUDIT["risky_comfort_margin_c"], BUILDING["comfort_min"]], "color": "#fff3cc"},
                {"range": [BUILDING["comfort_min"], BUILDING["comfort_max"]], "color": "#ccffcc"},
                {"range": [BUILDING["comfort_max"], BUILDING["comfort_max"] + AUDIT["risky_comfort_margin_c"]], "color": "#fff3cc"},
                {"range": [BUILDING["comfort_max"] + AUDIT["risky_comfort_margin_c"], 40], "color": "#ffcccc"},
            ],
        },
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Explain the rules directly
# ---------------------------------------------------------------------------
st.subheader("The Audit Rules (as configured in `config.py`)")

rule1, rule2, rule3 = st.columns(3)
with rule1:
    st.markdown("#### 🔴 RISKY → OVERRIDE")
    st.markdown(
        f"Triggered when the **predicted** indoor temperature after the action "
        f"would land more than **{AUDIT['risky_comfort_margin_c']}°C** outside "
        f"the comfort band `[{BUILDING['comfort_min']}, {BUILDING['comfort_max']}]`.\n\n"
        f"Response: the action is replaced with a safe fallback that pushes "
        f"firmly back toward the comfort center "
        f"({BUILDING['comfort_center']}°C) at "
        f"{AUDIT['safe_override_power_frac']*100:.0f}% power."
    )
with rule2:
    st.markdown("#### 🟠 WASTEFUL → CORRECT")
    st.markdown(
        f"Triggered when the building is **already comfortable** (within "
        f"{AUDIT['wasteful_comfort_slack_c']}°C of either comfort boundary) "
        f"but the proposed action still uses "
        f"**≥{AUDIT['wasteful_power_threshold_frac']*100:.0f}%** HVAC power.\n\n"
        f"Response: the action magnitude is scaled down to a gentler, "
        f"more efficient level."
    )
with rule3:
    st.markdown("#### 🟢 GOOD → KEEP")
    st.markdown(
        "Everything else: the action keeps the building within a reasonable "
        "range with proportionate effort.\n\n"
        "Response: the DRL controller's proposed action is applied unchanged."
    )

st.divider()
st.subheader("Try these preset scenarios")
p1, p2, p3, p4 = st.columns(4)
if p1.button("😊 Comfortable + gentle action", use_container_width=True):
    st.session_state.clear()
    st.rerun()
p2.caption("Set indoor=23°C, action≈0.2 manually above to see GOOD")
p3.caption("Set indoor=23°C, action=1.0 manually above to see WASTEFUL")
p4.caption("Set indoor=32°C, action=0.0 manually above to see RISKY")
