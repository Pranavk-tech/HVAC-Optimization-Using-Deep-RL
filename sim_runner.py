"""
Shared simulation-running utilities used by train.py, evaluate.py, and the
Streamlit app (app.py). Having ONE place that runs "agent through the closed
loop for N steps" keeps the CLI tools and the dashboard perfectly consistent.
"""

import numpy as np
import pandas as pd

from environment import BuildingEnv
from policy_audit import PolicyAuditor


def run_drl_policy(agent, seed=123, steps=None, cfg_building=None, deterministic=False, env=None):
    """Runs the full closed loop: DRL controller -> policy audit -> HVAC -> feedback.
    Returns a pandas DataFrame, one row per simulated step.

    Pass a pre-built `env` (e.g. one constructed with real weather series via
    BuildingEnv(outdoor_temp_series=..., humidity_series=...)) to drive the
    simulation with real data instead of the synthetic default.
    """
    if env is None:
        env = BuildingEnv(cfg=cfg_building, seed=seed)
    auditor = PolicyAuditor(building_cfg=cfg_building or env.cfg)
    obs, _ = env.reset()
    steps = steps or env.cfg["episode_length"]

    rows = []
    for t in range(steps):
        if deterministic:
            # use the policy mean directly (no sampling noise) for a "clean" run
            mean, _ = agent.policy.forward(obs.reshape(1, -1))
            raw_action = float(np.clip(mean[0], -1, 1))
        else:
            raw_action, _, _, _ = agent.act(obs)

        audit_result = auditor.audit(env, raw_action)
        final_action = audit_result.final_action

        next_obs, reward, terminated, truncated, info = env.step(final_action)

        rows.append({
            "t": t,
            "controller": "DRL + Policy Audit",
            "indoor_temp": info["indoor_temp"],
            "outdoor_temp": info["outdoor_temp"],
            "occupancy": info["occupancy"],
            "price": info["price"],
            "raw_action": raw_action,
            "final_action": final_action,
            "energy_kwh": info["energy_kwh"],
            "energy_cost": info["energy_cost"],
            "comfort_violation": info["comfort_violation"],
            "audit_label": audit_result.label.value,
            "audit_decision": audit_result.decision.value,
            "reward": reward,
        })
        obs = next_obs
        if terminated or truncated:
            break

    return pd.DataFrame(rows)


def run_baseline_policy(controller, seed=123, steps=None, cfg_building=None, env=None):
    """Runs a rule-based baseline controller through the same building environment,
    with NO policy audit stage (since it's not a learned/risky policy).

    Pass a pre-built `env` to drive the simulation with real weather data."""
    if env is None:
        env = BuildingEnv(cfg=cfg_building, seed=seed)
    obs, _ = env.reset()
    steps = steps or env.cfg["episode_length"]

    rows = []
    for t in range(steps):
        action = controller.act(env)
        next_obs, reward, terminated, truncated, info = env.step(action)

        rows.append({
            "t": t,
            "controller": controller.name,
            "indoor_temp": info["indoor_temp"],
            "outdoor_temp": info["outdoor_temp"],
            "occupancy": info["occupancy"],
            "price": info["price"],
            "raw_action": action,
            "final_action": action,
            "energy_kwh": info["energy_kwh"],
            "energy_cost": info["energy_cost"],
            "comfort_violation": info["comfort_violation"],
            "audit_label": "N/A",
            "audit_decision": "N/A",
            "reward": reward,
        })
        obs = next_obs
        if terminated or truncated:
            break

    return pd.DataFrame(rows)


def summarize(df):
    """Compact summary stats used across CLI + dashboard."""
    n = len(df)
    return {
        "total_energy_kwh": df["energy_kwh"].sum(),
        "total_cost": df["energy_cost"].sum(),
        "total_comfort_violation": df["comfort_violation"].sum(),
        "avg_comfort_violation": df["comfort_violation"].mean(),
        "pct_time_comfortable": (df["comfort_violation"] == 0).mean() * 100,
        "pct_good": (df["audit_label"] == "GOOD").mean() * 100 if "audit_label" in df else None,
        "pct_wasteful": (df["audit_label"] == "WASTEFUL").mean() * 100 if "audit_label" in df else None,
        "pct_risky": (df["audit_label"] == "RISKY").mean() * 100 if "audit_label" in df else None,
    }
