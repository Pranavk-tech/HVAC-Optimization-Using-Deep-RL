"""
Runs a trained policy for one full day, applying the same
BUILDING -> DRL CONTROLLER -> POLICY AUDIT -> HVAC loop (no training),
and produces plots of temperature, energy, cost, and audit decisions.

Run:
    python evaluate.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import PPO, BUILDING, MODEL_DIR, PLOT_DIR
from environment import BuildingEnv
from policy_audit import PolicyAuditor
from ppo_numpy import PPOAgent


def evaluate(model_path=None, episode_length=None):
    os.makedirs(PLOT_DIR, exist_ok=True)
    model_path = model_path or os.path.join(MODEL_DIR, "ppo_hvac_agent.npz")

    env = BuildingEnv(seed=123)
    auditor = PolicyAuditor()
    agent = PPOAgent(obs_dim=env.obs_dim, cfg=PPO, seed=123)

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded trained model from {model_path}")
    else:
        print("WARNING: no trained model found, evaluating an untrained (random) policy.")

    steps = episode_length or BUILDING["episode_length"]
    obs, _ = env.reset()

    records = []
    for t in range(steps):
        raw_action, _, _, mean = agent.act(obs)
        audit_result = auditor.audit(env, raw_action)
        final_action = audit_result.final_action

        next_obs, reward, terminated, truncated, info = env.step(final_action)

        records.append({
            "t": t,
            "indoor_temp": info["indoor_temp"],
            "outdoor_temp": info["outdoor_temp"],
            "price": info["price"],
            "raw_action": raw_action,
            "final_action": final_action,
            "energy_kwh": info["energy_kwh"],
            "energy_cost": info["energy_cost"],
            "comfort_violation": info["comfort_violation"],
            "audit_label": audit_result.label.value,
        })
        obs = next_obs
        if terminated or truncated:
            break

    _plot(records)
    _summary(records)
    return records


def _summary(records):
    total_cost = sum(r["energy_cost"] for r in records)
    total_kwh = sum(r["energy_kwh"] for r in records)
    total_violation = sum(r["comfort_violation"] for r in records)
    n = len(records)
    labels = [r["audit_label"] for r in records]
    print("\n--- Evaluation summary (1 simulated day) ---")
    print(f"Total energy used:      {total_kwh:.2f} kWh")
    print(f"Total energy cost:      ${total_cost:.2f}")
    print(f"Total comfort violation:{total_violation:.2f} degree-steps")
    print(f"Audit breakdown: GOOD={labels.count('GOOD')/n*100:.1f}%  "
          f"WASTEFUL={labels.count('WASTEFUL')/n*100:.1f}%  "
          f"RISKY={labels.count('RISKY')/n*100:.1f}%")


def _plot(records):
    t = [r["t"] for r in records]
    indoor = [r["indoor_temp"] for r in records]
    outdoor = [r["outdoor_temp"] for r in records]
    cost = np.cumsum([r["energy_cost"] for r in records])
    final_action = [r["final_action"] for r in records]
    labels = [r["audit_label"] for r in records]

    color_map = {"GOOD": "#2ca02c", "WASTEFUL": "#ff7f0e", "RISKY": "#d62728"}
    colors = [color_map[l] for l in labels]

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    axes[0].plot(t, indoor, label="Indoor Temp", color="#1f77b4", linewidth=2)
    axes[0].plot(t, outdoor, label="Outdoor Temp", color="gray", linestyle="--", alpha=0.6)
    axes[0].axhline(BUILDING["comfort_min"], color="green", linestyle=":", alpha=0.5)
    axes[0].axhline(BUILDING["comfort_max"], color="green", linestyle=":", alpha=0.5, label="Comfort band")
    axes[0].set_ylabel("Temp (C)")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Indoor vs Outdoor Temperature")

    axes[1].bar(t, final_action, color=colors, width=1.0)
    axes[1].set_ylabel("HVAC action\n(-1 cool .. +1 heat)")
    axes[1].set_title("Final Applied HVAC Action (colored by audit label)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in color_map.values()]
    axes[1].legend(handles, color_map.keys(), loc="upper right")

    axes[2].plot(t, cost, color="#9467bd", linewidth=2)
    axes[2].set_ylabel("Cumulative energy cost ($)")
    axes[2].set_xlabel("Step (15-min intervals)")
    axes[2].set_title("Cumulative Energy Cost")

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "evaluation.png")
    plt.savefig(out_path, dpi=140)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    evaluate()
