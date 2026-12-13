"""
POLICY AUDIT block from the diagram.

Sits between "HVAC ACTION" (raw DRL output) and the actual HVAC execution.
For every proposed action it:
  1. Predicts the likely outcome (using the env's cheap lookahead model)
  2. Classifies the action as GOOD / WASTEFUL / RISKY
  3. Decides what to actually do:
       GOOD     -> KEEP PPO action unchanged
       WASTEFUL -> CORRECT PPO action (scale it down toward efficient level)
       RISKY    -> OVERRIDE PPO action with a safe fallback

Also produces the audit label that gets written into the FEEDBACK store,
closing the loop described in the diagram.
"""

from dataclasses import dataclass
from enum import Enum
import numpy as np
from config import BUILDING, AUDIT


class AuditLabel(str, Enum):
    GOOD = "GOOD"
    WASTEFUL = "WASTEFUL"
    RISKY = "RISKY"


class AuditDecision(str, Enum):
    KEEP = "KEEP_PPO"
    CORRECT = "CORRECT_PPO"
    OVERRIDE = "OVERRIDE_PPO"


@dataclass
class AuditResult:
    label: AuditLabel
    decision: AuditDecision
    raw_action: float
    final_action: float
    predicted_temp: float
    reason: str


class PolicyAuditor:
    """Rule-based auditor. Deterministic and cheap so it can run every step."""

    def __init__(self, building_cfg=None, audit_cfg=None):
        self.b_cfg = building_cfg or BUILDING
        self.a_cfg = audit_cfg or AUDIT

    def audit(self, env, raw_action: float) -> AuditResult:
        raw_action = float(np.clip(raw_action, -1.0, 1.0))
        predicted_temp = env.predicted_next_temp(raw_action)

        comfort_min = self.b_cfg["comfort_min"]
        comfort_max = self.b_cfg["comfort_max"]
        comfort_center = self.b_cfg["comfort_center"]

        # --- 1) RISKY check: predicted temp lands (or stays) badly outside band
        risky_margin = self.a_cfg["risky_comfort_margin_c"]
        is_risky = (
            predicted_temp < comfort_min - risky_margin
            or predicted_temp > comfort_max + risky_margin
        )

        if is_risky:
            safe_action = self._safe_override_action(env, predicted_temp)
            return AuditResult(
                label=AuditLabel.RISKY,
                decision=AuditDecision.OVERRIDE,
                raw_action=raw_action,
                final_action=safe_action,
                predicted_temp=predicted_temp,
                reason=(
                    f"Predicted temp {predicted_temp:.2f}C is outside safety "
                    f"margin [{comfort_min - risky_margin:.1f}, {comfort_max + risky_margin:.1f}]"
                ),
            )

        # --- 2) WASTEFUL check: high HVAC effort while already comfortable
        slack = self.a_cfg["wasteful_comfort_slack_c"]
        already_comfortable = (
            comfort_min + slack <= env.indoor_temp <= comfort_max - slack
        )
        high_effort = abs(raw_action) >= self.a_cfg["wasteful_power_threshold_frac"]

        if already_comfortable and high_effort:
            corrected_action = np.sign(raw_action) * self.a_cfg["wasteful_power_threshold_frac"] * 0.5
            return AuditResult(
                label=AuditLabel.WASTEFUL,
                decision=AuditDecision.CORRECT,
                raw_action=raw_action,
                final_action=float(corrected_action),
                predicted_temp=predicted_temp,
                reason=(
                    f"Indoor temp {env.indoor_temp:.2f}C already comfortable; "
                    f"action effort {abs(raw_action):.2f} is excessive"
                ),
            )

        # --- 3) Otherwise GOOD: keep the policy's action unchanged
        return AuditResult(
            label=AuditLabel.GOOD,
            decision=AuditDecision.KEEP,
            raw_action=raw_action,
            final_action=raw_action,
            predicted_temp=predicted_temp,
            reason="Action keeps the building within comfort band with reasonable effort",
        )

    def _safe_override_action(self, env, predicted_temp):
        """Safe fallback: push firmly back toward comfort center."""
        comfort_center = self.b_cfg["comfort_center"]
        direction = 1.0 if predicted_temp < comfort_center else -1.0
        # direction convention: action<0 cools, action>0 heats (see environment.py)
        # if predicted temp too low -> need heating -> positive action
        # if predicted temp too high -> need cooling -> negative action
        magnitude = self.a_cfg["safe_override_power_frac"]
        return float(direction * magnitude)
