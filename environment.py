"""
BUILDING + SENSOR DATA block from the diagram.

A lightweight but physically-plausible thermal simulation of a single-zone
building with an HVAC unit. Exposes a Gymnasium-style API (reset/step) so the
DRL controller can interact with it like any RL environment.

Observation (sensor data):
    [indoor_temp, outdoor_temp, occupancy_frac, humidity_frac,
     energy_price, hvac_status(-1..1), time_of_day_frac]

Action:
    Single continuous value in [-1, 1] representing HVAC effort direction and
    magnitude: negative = cooling, positive = heating, 0 = off.
    (magnitude scales HVAC power up to hvac_max_power_kw)
"""

import numpy as np
from config import BUILDING, PRICE_OFF_PEAK, PRICE_MID_PEAK, PRICE_ON_PEAK, REWARD


def _price_for_step(step_idx, steps_per_day):
    """Simple time-of-use pricing curve across the day."""
    frac = (step_idx % steps_per_day) / steps_per_day
    if 0.29 <= frac < 0.375 or 0.70 <= frac < 0.83:   # morning/evening ramps
        return PRICE_MID_PEAK
    if 0.375 <= frac < 0.70:                           # daytime peak
        return PRICE_ON_PEAK
    return PRICE_OFF_PEAK


def _occupancy_for_step(step_idx, steps_per_day):
    """Rough office occupancy curve: empty at night, full during work hours."""
    frac = (step_idx % steps_per_day) / steps_per_day
    if 0.375 <= frac <= 0.75:  # ~9am - 6pm
        base = 0.85
    elif 0.29 <= frac < 0.375 or 0.75 < frac <= 0.83:
        base = 0.4
    else:
        base = 0.05
    return float(np.clip(base + np.random.normal(0, 0.05), 0, 1))


class BuildingEnv:
    """Single-zone building thermal environment (Gymnasium-style, dependency-free)."""

    obs_dim = 7
    action_dim = 1

    def __init__(self, cfg=None, seed=None, outdoor_temp_series=None, humidity_series=None,
                 weather_source="synthetic"):
        """
        outdoor_temp_series / humidity_series: optional arrays of length
        episode_length providing REAL outdoor temperature / humidity for each
        step (e.g. fetched from a weather API and resampled to match
        episode_length). When provided, these replace the synthetic
        sine-wave weather model. weather_source is purely descriptive
        metadata (e.g. "Bengaluru, India — 2026-08-30") shown in the UI.
        """
        self.cfg = cfg or BUILDING
        self.steps_per_day = self.cfg["episode_length"]
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.indoor_temp = self.cfg["comfort_center"]
        self.prev_action = 0.0
        self._episode_log = []

        self.outdoor_temp_series = (
            np.asarray(outdoor_temp_series, dtype=np.float32) if outdoor_temp_series is not None else None
        )
        self.humidity_series = (
            np.asarray(humidity_series, dtype=np.float32) if humidity_series is not None else None
        )
        self.weather_source = weather_source  # "synthetic" or a description of the real source

    # -- Gymnasium-style API -------------------------------------------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.indoor_temp = self.cfg["comfort_center"] + self.rng.normal(0, 1.0)
        self.prev_action = 0.0
        self._episode_log = []
        return self._get_obs(), {}

    def step(self, action):
        """
        action: float in [-1, 1]. This is the FINAL action actually applied to
        the HVAC (i.e. after the policy-audit stage has kept/corrected/overridden it).
        Returns: obs, reward, terminated, truncated, info
        """
        action = float(np.clip(action, -1.0, 1.0))

        outdoor_temp = self._outdoor_temp(self.t)
        occupancy = _occupancy_for_step(self.t, self.steps_per_day)
        price = _price_for_step(self.t, self.steps_per_day)

        hvac_power_kw = abs(action) * self.cfg["hvac_max_power_kw"]
        cooling_effect = action * self.cfg["hvac_cooling_gain"]  # action<0 cools, action>0 heats

        # Thermal dynamics: envelope leak toward outdoor + occupancy heat + HVAC effect
        leak = self.cfg["envelope_leak"] * (outdoor_temp - self.indoor_temp) / self.cfg["thermal_mass"]
        occ_gain = self.cfg["occupancy_heat_gain"] * occupancy / self.cfg["thermal_mass"]
        noise = self.rng.normal(0, 0.05)

        self.indoor_temp = self.indoor_temp + leak + occ_gain + cooling_effect + noise

        energy_kwh = hvac_power_kw * (self.cfg["step_minutes"] / 60.0)
        energy_cost = energy_kwh * price

        comfort_violation = max(
            0.0,
            self.cfg["comfort_min"] - self.indoor_temp,
            self.indoor_temp - self.cfg["comfort_max"],
        )

        smoothness_penalty = abs(action - self.prev_action)

        reward = -(
            REWARD["energy_cost_weight"] * energy_cost
            + REWARD["comfort_violation_weight"] * comfort_violation
            + REWARD["action_smoothness_weight"] * smoothness_penalty
        )

        info = {
            "indoor_temp": self.indoor_temp,
            "outdoor_temp": outdoor_temp,
            "occupancy": occupancy,
            "price": price,
            "energy_kwh": energy_kwh,
            "energy_cost": energy_cost,
            "comfort_violation": comfort_violation,
            "hvac_power_kw": hvac_power_kw,
        }
        self._episode_log.append(info)

        self.prev_action = action
        self.t += 1
        terminated = False
        truncated = self.t >= self.cfg["episode_length"]

        return self._get_obs(), reward, terminated, truncated, info

    # -- helpers --------------------------------------------------------------
    def _outdoor_temp(self, step_idx):
        if self.outdoor_temp_series is not None:
            idx = step_idx % len(self.outdoor_temp_series)
            return float(self.outdoor_temp_series[idx])
        frac = (step_idx % self.steps_per_day) / self.steps_per_day
        # Warmest mid-afternoon, coolest before dawn (sinusoidal day cycle)
        return (
            self.cfg["outdoor_temp_mean"]
            + self.cfg["outdoor_temp_amplitude"] * np.sin(2 * np.pi * (frac - 0.3))
        )

    def _humidity(self, step_idx):
        if self.humidity_series is not None:
            idx = step_idx % len(self.humidity_series)
            return float(self.humidity_series[idx])
        return 0.5 + 0.1 * np.sin(2 * np.pi * (step_idx % self.steps_per_day) / self.steps_per_day)

    def _get_obs(self):
        outdoor_temp = self._outdoor_temp(self.t)
        occupancy = _occupancy_for_step(self.t, self.steps_per_day)
        humidity = self._humidity(self.t)
        price = _price_for_step(self.t, self.steps_per_day)
        time_frac = (self.t % self.steps_per_day) / self.steps_per_day

        # Inputs are scaled to roughly [-1, 1] so the tanh policy network does not saturate.
        obs = np.array([
            (self.indoor_temp - self.cfg["comfort_center"]) / 5.0,
            (outdoor_temp - self.cfg["comfort_center"]) / 10.0,
            occupancy,
            humidity,
            price / PRICE_ON_PEAK,
            self.prev_action,
            time_frac,
        ], dtype=np.float32)
        return obs

    def predicted_next_temp(self, action):
        """Cheap one-step lookahead used by the Policy Audit stage to reason
        about the *consequence* of an action before/without applying it."""
        outdoor_temp = self._outdoor_temp(self.t)
        occupancy = _occupancy_for_step(self.t, self.steps_per_day)
        cooling_effect = action * self.cfg["hvac_cooling_gain"]  # action<0 cools, action>0 heats
        leak = self.cfg["envelope_leak"] * (outdoor_temp - self.indoor_temp) / self.cfg["thermal_mass"]
        occ_gain = self.cfg["occupancy_heat_gain"] * occupancy / self.cfg["thermal_mass"]
        return self.indoor_temp + leak + occ_gain + cooling_effect
