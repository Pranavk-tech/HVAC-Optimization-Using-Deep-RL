"""
FEEDBACK block from the diagram.

Stores experience tuples: state, action taken (post-audit), result
(energy, comfort, cost), and the audit label (good/wasteful/risky).
This is used both for PPO's own advantage/return calculation AND written out
as a CSV so you can inspect exactly how the closed loop behaved over time.
"""

import csv
import os
import numpy as np


class FeedbackBuffer:
    def __init__(self):
        self.records = []

    def add(self, state, raw_action, final_action, reward, next_state, done,
             log_prob, value, audit_label, audit_decision, info):
        self.records.append({
            "state": np.asarray(state, dtype=np.float32),
            "raw_action": float(raw_action),
            "final_action": float(final_action),
            "reward": float(reward),
            "next_state": np.asarray(next_state, dtype=np.float32),
            "done": bool(done),
            "log_prob": float(log_prob),
            "value": float(value),
            "audit_label": audit_label,
            "audit_decision": audit_decision,
            "indoor_temp": info.get("indoor_temp"),
            "energy_cost": info.get("energy_cost"),
            "comfort_violation": info.get("comfort_violation"),
        })

    def clear(self):
        self.records = []

    def __len__(self):
        return len(self.records)

    # -- exports for PPO update -------------------------------------------------
    def as_arrays(self):
        states = np.array([r["state"] for r in self.records], dtype=np.float32)
        actions = np.array([r["final_action"] for r in self.records], dtype=np.float32)
        rewards = np.array([r["reward"] for r in self.records], dtype=np.float32)
        dones = np.array([r["done"] for r in self.records], dtype=np.float32)
        log_probs = np.array([r["log_prob"] for r in self.records], dtype=np.float32)
        values = np.array([r["value"] for r in self.records], dtype=np.float32)
        return states, actions, rewards, dones, log_probs, values

    def audit_summary(self):
        labels = [r["audit_label"] for r in self.records]
        total = max(len(labels), 1)
        return {
            "GOOD": labels.count("GOOD") / total,
            "WASTEFUL": labels.count("WASTEFUL") / total,
            "RISKY": labels.count("RISKY") / total,
        }

    def to_csv(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        fieldnames = [
            "raw_action", "final_action", "reward", "audit_label", "audit_decision",
            "indoor_temp", "energy_cost", "comfort_violation",
        ]
        write_header = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for r in self.records:
                writer.writerow({k: r[k] for k in fieldnames})
