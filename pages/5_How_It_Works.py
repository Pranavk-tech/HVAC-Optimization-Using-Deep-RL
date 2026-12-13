"""
PAGE: How It Works
A self-contained explanation of the project's methodology, meant to be read
aloud or shown during a presentation — covers the problem statement, the RL
formulation, the audit layer's role, and honest limitations.
"""

import streamlit as st

st.set_page_config(page_title="How It Works", page_icon="📘", layout="wide")
st.title("📘 How It Works")

st.markdown("""
## Problem Statement

Heating, ventilation, and air conditioning (HVAC) systems account for a large
share of total building energy consumption. Conventional controllers
(thermostats, fixed schedules) are simple and safe, but they are *reactive*
— they don't anticipate occupancy, weather, or time-of-use electricity
pricing, so they waste energy maintaining comfort more aggressively than
necessary, or maintain comfort poorly during transitions.

**Deep Reinforcement Learning (DRL)** can learn a control policy that
anticipates these factors and optimizes the trade-off between energy cost
and occupant comfort. But a *learned* policy carries risk: during training,
or when it encounters conditions it hasn't seen, it can propose actions that
are inefficient or unsafe. This project adds a **Policy Audit** layer that
sits between the DRL agent's proposed action and the real HVAC system,
catching and correcting those cases — the way a supervisor might review a
junior engineer's decisions before they're executed.
""")

st.divider()

st.markdown("""
## The Reinforcement Learning Formulation

| Element | Definition |
|---|---|
| **Agent** | PPO (Proximal Policy Optimization) controller |
| **Environment** | Single-zone building thermal simulation |
| **State (observation)** | Indoor temp, outdoor temp, occupancy, humidity, energy price, previous action, time of day (7 values) |
| **Action** | Continuous value in [-1, 1]: HVAC cooling/heating effort |
| **Reward** | `-(energy_cost + 4 × comfort_violation + 0.05 × action_jerkiness)` |
| **Episode** | One simulated day (96 steps of 15 minutes each) |

The reward function is intentionally a *weighted trade-off* — pure energy
minimization would let the building drift far outside comfortable
temperatures, and pure comfort maximization would run the HVAC at full power
constantly. The weights (`config.py` → `REWARD`) encode the relative
importance of each objective and can be tuned.
""")

st.divider()

st.markdown("""
## Why PPO?

PPO (Schulman et al., 2017) is a widely used policy-gradient algorithm
chosen here because it:
- Handles **continuous action spaces** naturally (HVAC effort is a
  continuous dial, not discrete on/off states)
- Uses a **clipped surrogate objective** that prevents any single update
  from changing the policy too drastically — important for a system that
  will eventually control real equipment
- Is relatively simple to implement from scratch, which this project does
  in pure NumPy (`ppo_numpy.py`) rather than depending on PyTorch or
  Stable-Baselines3, keeping the codebase transparent and easy to inspect
  line-by-line for a course project or thesis defense
""")

st.divider()

st.markdown("""
## The Policy Audit Layer

The audit is a deterministic, rule-based module (`policy_audit.py`) — not
itself a learned component — so its behavior is fully predictable and
explainable, which matters for any system that will eventually touch real
building equipment.

For every action the DRL controller proposes, the audit:

1. **Predicts the outcome** using a one-step lookahead model of the building
2. **Classifies** the action:
   - 🔴 **RISKY** — predicted temperature would land more than a safety
     margin outside the comfort band → **OVERRIDE** with a safe fallback
     action that pushes back toward the comfort center
   - 🟠 **WASTEFUL** — the building is already comfortable but the action
     still uses high HVAC effort → **CORRECT** by scaling the action down
   - 🟢 **GOOD** — otherwise → **KEEP** the proposed action unchanged
3. **Logs** the decision as feedback (state, action, outcome, label) for
   inspection and, in a full deployment, for further policy refinement

This mirrors a common pattern in safety-critical ML systems: the learned
component proposes, and a simpler, auditable rule-based component disposes.
""")

st.divider()

st.markdown("""
## Honest Limitations (worth stating in a presentation)

- **Simulation, not a real building.** The thermal model (`environment.py`)
  is a simplified single-zone RC-style approximation. It captures realistic
  qualitative dynamics (envelope heat leak, occupancy heat gain, HVAC
  cooling/heating effect, time-of-use pricing) but is not calibrated against
  a real building's EnergyPlus/Modelica model or real BMS data.
- **The Policy Audit is rule-based, not learned.** This is a deliberate
  design choice for safety and explainability, but it means the audit
  thresholds (`config.py` → `AUDIT`) are hand-tuned rather than optimized.
- **Single-zone.** Real commercial buildings have multiple zones with
  interacting thermal dynamics; this project models one zone for clarity.
- **No adversarial/edge-case testing.** The comparison against baselines
  uses the same simulated physics for both, which is a fair like-for-like
  comparison but doesn't test transfer to a different building or climate.

Framing these clearly is usually more persuasive to an academic audience
than overstating the results — it shows you understand the boundary between
what the project demonstrates and what a production deployment would still
require.
""")

st.divider()

st.markdown("""
## Suggested Talking Points for a Presentation

1. **Motivate the problem** — HVAC energy use, reactive vs. predictive control
2. **Explain the RL formulation** — state/action/reward, why PPO
3. **Explain why an audit layer is needed** — RL policies can be risky, especially early in training; show the *Training Analytics* page's audit-label evolution chart as evidence the closed loop is working
4. **Show the live simulation** — walk through one simulated day step-by-step
5. **Show the DRL vs Baseline comparison** — this is your strongest result
6. **State limitations honestly** — simulation fidelity, rule-based audit, single-zone
7. **Discuss future work** — calibrate against EnergyPlus, multi-zone, learned audit thresholds, real BMS integration
""")
