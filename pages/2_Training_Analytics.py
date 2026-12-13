"""
PAGE: Training Analytics
Visualizes how the PPO agent's behavior evolved over training: reward curve,
losses, KL divergence, and — most importantly for this project — how the
distribution of GOOD / WASTEFUL / RISKY audit labels shifted as the policy
learned (this is the clearest evidence that the closed loop is working).
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import LOG_DIR

st.set_page_config(page_title="Training Analytics", page_icon="📈", layout="wide")
st.title("📈 Training Analytics")
st.markdown("How the PPO agent's policy evolved across training iterations.")

history_path = os.path.join(LOG_DIR, "training_history.csv")
if not os.path.exists(history_path):
    st.error("No training history found. Run `python train.py` in your terminal first, then refresh this page.")
    st.stop()

hist = pd.read_csv(history_path)

# ---------------------------------------------------------------------------
# Headline metrics: before vs after
# ---------------------------------------------------------------------------
first, last = hist.iloc[0], hist.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean Episode Reward", f"{last['mean_episode_reward']:.1f}",
          delta=f"{last['mean_episode_reward'] - first['mean_episode_reward']:.1f}")
c2.metric("GOOD Actions", f"{last['pct_good']*100:.1f}%",
          delta=f"{(last['pct_good'] - first['pct_good'])*100:.1f} pts")
c3.metric("RISKY Actions (overridden)", f"{last['pct_risky']*100:.1f}%",
          delta=f"{(last['pct_risky'] - first['pct_risky'])*100:.1f} pts", delta_color="inverse")
c4.metric("Training Iterations", f"{len(hist)}")

st.divider()

# ---------------------------------------------------------------------------
# Reward curve
# ---------------------------------------------------------------------------
st.subheader("Reward Over Training")
fig_reward = go.Figure()
fig_reward.add_trace(go.Scatter(
    x=hist["iteration"], y=hist["mean_episode_reward"],
    line=dict(color="#1f77b4", width=2), name="Mean Episode Reward",
))
# rolling average for readability
if len(hist) > 10:
    roll = hist["mean_episode_reward"].rolling(10, min_periods=1).mean()
    fig_reward.add_trace(go.Scatter(
        x=hist["iteration"], y=roll, line=dict(color="#d62728", width=3),
        name="10-iteration rolling average",
    ))
fig_reward.update_layout(height=400, xaxis_title="Training Iteration", yaxis_title="Mean Episode Reward",
                          hovermode="x unified")
st.plotly_chart(fig_reward, use_container_width=True)

st.caption(
    "Reward combines negative energy cost, negative comfort violation, and a small "
    "action-smoothness penalty — so it should trend upward (less negative) as the "
    "policy improves at balancing energy savings against comfort."
)

st.divider()

# ---------------------------------------------------------------------------
# Audit label evolution — the key "closed loop working" evidence
# ---------------------------------------------------------------------------
st.subheader("Policy Audit Outcomes Over Training")
st.markdown(
    "This is the clearest signal that the **Policy Audit safety layer** is doing its "
    "job: early on, the untrained policy proposes many risky actions that get "
    "overridden; as training progresses, the policy learns to propose actions the "
    "audit approves directly."
)

fig_audit = go.Figure()
fig_audit.add_trace(go.Scatter(
    x=hist["iteration"], y=hist["pct_good"] * 100, name="GOOD (kept)",
    stackgroup="one", line=dict(color="#2ca02c"),
))
fig_audit.add_trace(go.Scatter(
    x=hist["iteration"], y=hist["pct_wasteful"] * 100, name="WASTEFUL (corrected)",
    stackgroup="one", line=dict(color="#ff7f0e"),
))
fig_audit.add_trace(go.Scatter(
    x=hist["iteration"], y=hist["pct_risky"] * 100, name="RISKY (overridden)",
    stackgroup="one", line=dict(color="#d62728"),
))
fig_audit.update_layout(height=400, xaxis_title="Training Iteration",
                         yaxis_title="% of actions", hovermode="x unified")
st.plotly_chart(fig_audit, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# PPO internals
# ---------------------------------------------------------------------------
st.subheader("PPO Optimization Internals")
col1, col2 = st.columns(2)

with col1:
    fig_loss = make_subplots(specs=[[{"secondary_y": True}]])
    fig_loss.add_trace(go.Scatter(x=hist["iteration"], y=hist["policy_loss"],
                                    name="Policy Loss", line=dict(color="#e377c2")), secondary_y=False)
    fig_loss.add_trace(go.Scatter(x=hist["iteration"], y=hist["value_loss"],
                                    name="Value Loss", line=dict(color="#17becf")), secondary_y=True)
    fig_loss.update_layout(height=350, title="Policy & Value Loss", hovermode="x unified")
    fig_loss.update_yaxes(title_text="Policy Loss", secondary_y=False)
    fig_loss.update_yaxes(title_text="Value Loss", secondary_y=True)
    st.plotly_chart(fig_loss, use_container_width=True)

with col2:
    fig_kl = go.Figure()
    fig_kl.add_trace(go.Scatter(x=hist["iteration"], y=hist["approx_kl"],
                                  line=dict(color="#8c564b"), name="Approx KL"))
    fig_kl.add_hline(y=0.03, line_dash="dash", line_color="red",
                      annotation_text="target_kl early-stop threshold")
    fig_kl.update_layout(height=350, title="KL Divergence per Update",
                          xaxis_title="Iteration", yaxis_title="Approx KL")
    st.plotly_chart(fig_kl, use_container_width=True)

st.caption(
    "**Policy/Value loss**: standard PPO diagnostics — trends matter more than "
    "absolute values. **KL divergence**: measures how much the policy changed per "
    "update; our training loop stops early within an update if this exceeds the "
    "target, which keeps learning stable (a trust-region safeguard)."
)

with st.expander("View raw training history table"):
    st.dataframe(hist, use_container_width=True)
    st.download_button("⬇️ Download training history CSV", hist.to_csv(index=False).encode(),
                        "training_history.csv", "text/csv")
