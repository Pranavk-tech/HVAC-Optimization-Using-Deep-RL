"""
CLOSED LOOP training script — wires together every block in the diagram:

  BUILDING -> SENSOR DATA -> DRL CONTROLLER -> HVAC ACTION -> POLICY AUDIT
  -> (KEEP / CORRECT / OVERRIDE) -> HVAC -> ENERGY + COMFORT -> FEEDBACK
  -> POLICY AUDIT (next cycle) -> back to BUILDING

Run:
    python train.py
"""

import os
import time
import numpy as np
import pandas as pd

from config import PPO, BUILDING, LOG_DIR, MODEL_DIR
from environment import BuildingEnv
from policy_audit import PolicyAuditor
from feedback_buffer import FeedbackBuffer
from ppo_numpy import PPOAgent, compute_gae


def collect_rollout(env, agent, auditor, buffer, steps_per_iter):
    """Runs the BUILDING -> ... -> FEEDBACK loop for `steps_per_iter` env steps."""
    obs, _ = env.reset()
    ep_reward = 0.0
    ep_rewards_log = []

    for _ in range(steps_per_iter):
        # --- DRL CONTROLLER proposes an action ("HVAC ACTION" block) ---
        raw_action, log_prob, value, _mean = agent.act(obs)

        # --- POLICY AUDIT: classify + decide KEEP / CORRECT / OVERRIDE ---
        audit_result = auditor.audit(env, raw_action)
        final_action = audit_result.final_action

        # --- HVAC executes the final (kept/corrected/overridden) action ---
        next_obs, reward, terminated, truncated, info = env.step(final_action)
        done = terminated or truncated

        # --- FEEDBACK: store experience with audit label for inspection ---
        buffer.add(
            state=obs, raw_action=raw_action, final_action=final_action,
            reward=reward, next_state=next_obs, done=done,
            log_prob=log_prob, value=value,
            audit_label=audit_result.label.value,
            audit_decision=audit_result.decision.value,
            info=info,
        )

        ep_reward += reward
        obs = next_obs
        if done:
            ep_rewards_log.append(ep_reward)
            ep_reward = 0.0
            obs, _ = env.reset()

    # bootstrap value for the final state (for GAE)
    last_value = float(agent.value(obs)[0])
    return last_value, ep_rewards_log


def train(audit_in_training=True):
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    cfg = PPO
    np.random.seed(cfg["seed"])

    env = BuildingEnv(seed=cfg["seed"])
    if audit_in_training:
        auditor = PolicyAuditor()
    else:
        from experiments import NoAudit
        auditor = NoAudit()  # labels are still logged, but actions are not modified
    agent = PPOAgent(obs_dim=env.obs_dim, cfg=cfg, seed=cfg["seed"])

    history = []
    csv_path = os.path.join(LOG_DIR, "training_history.csv")
    if os.path.exists(csv_path):
        os.remove(csv_path)
    audit_csv_path = os.path.join(LOG_DIR, "audit_feedback.csv")
    if os.path.exists(audit_csv_path):
        os.remove(audit_csv_path)

    print(f"Starting training: {cfg['train_iters']} iterations x {cfg['steps_per_iter']} steps")
    start = time.time()

    for iteration in range(1, cfg["train_iters"] + 1):
        buffer = FeedbackBuffer()
        last_value, ep_rewards = collect_rollout(env, agent, auditor, buffer, cfg["steps_per_iter"])

        states, actions, rewards, dones, log_probs, values = buffer.as_arrays()
        advantages, returns = compute_gae(
            rewards, values, dones, last_value, cfg["gamma"], cfg["gae_lambda"]
        )

        stats = agent.update(states, actions, log_probs, advantages, returns)
        audit_summary = buffer.audit_summary()

        buffer.to_csv(audit_csv_path)

        mean_reward = float(np.mean(ep_rewards)) if ep_rewards else float(np.sum(rewards))
        row = {
            "iteration": iteration,
            "mean_episode_reward": mean_reward,
            "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"],
            "approx_kl": stats["approx_kl"],
            "action_std": stats["std"],
            "pct_good": audit_summary["GOOD"],
            "pct_wasteful": audit_summary["WASTEFUL"],
            "pct_risky": audit_summary["RISKY"],
        }
        history.append(row)

        if iteration % 10 == 0 or iteration == 1:
            elapsed = time.time() - start
            print(
                f"[{iteration:4d}/{cfg['train_iters']}] "
                f"reward={mean_reward:7.2f}  "
                f"good={audit_summary['GOOD']*100:5.1f}%  "
                f"wasteful={audit_summary['WASTEFUL']*100:5.1f}%  "
                f"risky={audit_summary['RISKY']*100:5.1f}%  "
                f"kl={stats['approx_kl']:.4f}  ({elapsed:.1f}s)"
            )

    pd.DataFrame(history).to_csv(csv_path, index=False)
    model_path = os.path.join(MODEL_DIR, "ppo_hvac_agent.npz")
    agent.save(model_path)

    print(f"\nTraining complete in {time.time() - start:.1f}s")
    print(f"Model saved to: {model_path}")
    print(f"Training history: {csv_path}")
    print(f"Full audit feedback log: {audit_csv_path}")


if __name__ == "__main__":
    import sys
    train(audit_in_training="--no-audit" not in sys.argv)
