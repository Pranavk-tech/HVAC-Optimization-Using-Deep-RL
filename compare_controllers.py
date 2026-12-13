"""
Runs the trained DRL+Audit controller AND both rule-based baselines across
many simulated days (different random seeds = different weather/occupancy
realizations) and saves a combined results CSV. This is what makes the
Streamlit dashboard's "DRL vs Baseline" comparison possible.

Run:
    python compare_controllers.py
"""

import os
import numpy as np
import pandas as pd

from config import PPO, MODEL_DIR, LOG_DIR
from ppo_numpy import PPOAgent
from environment import BuildingEnv
from baseline_controllers import ThermostatController, ScheduledController
from sim_runner import run_drl_policy, run_baseline_policy, summarize
import sim_runner, policy_audit


def compare(n_days=10, model_path=None):
    os.makedirs(LOG_DIR, exist_ok=True)
    model_path = model_path or os.path.join(MODEL_DIR, "ppo_hvac_agent.npz")

    dummy_env = BuildingEnv()
    agent = PPOAgent(obs_dim=dummy_env.obs_dim, cfg=PPO, seed=0)
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print("WARNING: no trained model found — train.py must be run first.")

    thermostat = ThermostatController()
    scheduled = ScheduledController()

    all_rows = []
    summary_rows = []

    for day in range(n_days):
        seed = 1000 + day

        df_drl = run_drl_policy(agent, seed=seed, deterministic=True)
        df_drl["day"] = day
        all_rows.append(df_drl)
        s = summarize(df_drl)
        s.update({"day": day, "controller": "DRL + Policy Audit"})
        summary_rows.append(s)

        df_thermo = run_baseline_policy(thermostat, seed=seed)
        df_thermo["day"] = day
        all_rows.append(df_thermo)
        s = summarize(df_thermo)
        s.update({"day": day, "controller": thermostat.name})
        summary_rows.append(s)

        df_sched = run_baseline_policy(scheduled, seed=seed)
        df_sched["day"] = day
        all_rows.append(df_sched)
        s = summarize(df_sched)
        s.update({"day": day, "controller": scheduled.name})
        summary_rows.append(s)

    combined = pd.concat(all_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows)

    combined_path = os.path.join(LOG_DIR, "comparison_timeseries.csv")
    summary_path = os.path.join(LOG_DIR, "comparison_summary.csv")
    combined.to_csv(combined_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Simulated {n_days} days for each of 3 controllers.")
    print(f"Timeseries saved to: {combined_path}")
    print(f"Summary saved to:    {summary_path}")
    print("\n--- Average per-day results ---")
    agg = summary.groupby("controller")[
        ["total_energy_kwh", "total_cost", "total_comfort_violation", "pct_time_comfortable"]
    ].mean().round(2)
    print(agg.to_string())

    return combined, summary


if __name__ == "__main__":
    compare(n_days=10)
