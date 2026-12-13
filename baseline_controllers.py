"""
BASELINE CONTROLLER — a classic rule-based (bang-bang / thermostat) HVAC
controller, included so the DRL agent's performance can be compared against
"how buildings are typically controlled today." This comparison is the
single most persuasive thing you can show a faculty member: it proves the
DRL + Policy Audit system isn't just "an AI project" but demonstrably beats
the conventional approach on cost and/or comfort.

Two baselines are provided:
  1. ThermostatController — simple on/off bang-bang control around comfort_center
  2. ScheduledController  — thermostat + night/weekend setback schedule
     (closer to what real commercial BMS systems do)
"""

import numpy as np
from config import BUILDING


class ThermostatController:
    """Classic bang-bang thermostat: full cool/heat when outside the band, off inside it."""

    name = "Rule-Based Thermostat"

    def __init__(self, cfg=None):
        self.cfg = cfg or BUILDING

    def act(self, env):
        temp = env.indoor_temp
        center = self.cfg["comfort_center"]
        band = (self.cfg["comfort_max"] - self.cfg["comfort_min"]) / 2

        if temp > self.cfg["comfort_max"] - 0.3:
            return -1.0   # full cooling
        elif temp < self.cfg["comfort_min"] + 0.3:
            return 1.0    # full heating
        elif temp > center:
            return -0.4   # gentle cooling
        elif temp < center:
            return 0.4    # gentle heating
        return 0.0


class ScheduledController:
    """Thermostat with a wider 'setback' comfort band outside office hours,
    similar to typical Building Management System (BMS) schedules."""

    name = "Scheduled Thermostat (BMS-style)"

    def __init__(self, cfg=None):
        self.cfg = cfg or BUILDING

    def act(self, env):
        steps_per_day = self.cfg["episode_length"]
        frac = (env.t % steps_per_day) / steps_per_day
        occupied_hours = 0.29 <= frac <= 0.83  # ~7am-8pm

        temp = env.indoor_temp
        if occupied_hours:
            lo, hi = self.cfg["comfort_min"], self.cfg["comfort_max"]
        else:
            # setback: allow wider drift overnight to save energy
            lo = self.cfg["comfort_min"] - 3.0
            hi = self.cfg["comfort_max"] + 3.0

        if temp > hi - 0.3:
            return -1.0
        elif temp < lo + 0.3:
            return 1.0
        elif temp > (lo + hi) / 2:
            return -0.3
        elif temp < (lo + hi) / 2:
            return 0.3
        return 0.0


BASELINES = {
    "thermostat": ThermostatController,
    "scheduled": ScheduledController,
}
