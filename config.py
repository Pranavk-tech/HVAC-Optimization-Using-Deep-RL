"""
Central configuration for the DRL HVAC Control + Policy Audit project.
Tune these values to change building physics, training length, and audit rules.
"""

# ---------------------------------------------------------------------------
# BUILDING / ENVIRONMENT PHYSICS
# ---------------------------------------------------------------------------
BUILDING = {
    "comfort_min": 21.0,          # deg C, lower bound of comfortable temperature
    "comfort_max": 25.0,          # deg C, upper bound of comfortable temperature
    "comfort_center": 23.0,       # deg C, ideal setpoint
    "outdoor_temp_mean": 30.0,    # deg C, average outdoor temp
    "outdoor_temp_amplitude": 6.0,# deg C, daily swing amplitude
    "thermal_mass": 8.0,          # higher = building temp changes more slowly
    "hvac_max_power_kw": 5.0,     # max electrical power of the HVAC unit
    "hvac_cooling_gain": 0.55,    # deg C change per kW of HVAC effort per step
    "envelope_leak": 0.12,        # how fast indoor temp drifts toward outdoor temp
    "occupancy_heat_gain": 0.35,  # deg C added per occupant fraction
    "episode_length": 96,         # steps per episode (96 * 15min = 24h)
    "step_minutes": 15,
}

# ---------------------------------------------------------------------------
# ENERGY PRICING (time-of-use, $/kWh), 96 steps across a day (15-min steps)
# ---------------------------------------------------------------------------
PRICE_OFF_PEAK = 0.10
PRICE_MID_PEAK = 0.18
PRICE_ON_PEAK = 0.32

# ---------------------------------------------------------------------------
# REWARD WEIGHTS
# ---------------------------------------------------------------------------
REWARD = {
    "energy_cost_weight": 1.0,     # weight on $ cost of energy used this step
    "comfort_violation_weight": 4.0,  # penalty weight per degree outside comfort band
    "action_smoothness_weight": 0.05, # small penalty for jerky HVAC changes
}

# ---------------------------------------------------------------------------
# POLICY AUDIT RULES  (the "POLICY AUDIT" block in the diagram)
# Classifies every action into GOOD / WASTEFUL / RISKY
# ---------------------------------------------------------------------------
AUDIT = {
    # RISKY: action pushes/keeps predicted indoor temp this far outside comfort band
    "risky_comfort_margin_c": 1.5,
    # WASTEFUL: action uses more than this fraction of max HVAC power while
    # the building is already well within the comfort band (comfort slack)
    "wasteful_power_threshold_frac": 0.6,
    "wasteful_comfort_slack_c": 0.75,
    # Safe fallback action used when OVERRIDE triggers (fraction of max power,
    # sign-directed automatically toward the comfort center at runtime)
    "safe_override_power_frac": 0.35,
}

# ---------------------------------------------------------------------------
# PPO / TRAINING HYPERPARAMETERS
# ---------------------------------------------------------------------------
PPO = {
    "hidden_size": 64,
    "gamma": 0.97,
    "gae_lambda": 0.95,
    "clip_ratio": 0.2,
    "policy_lr": 5e-5,
    "value_lr": 5e-4,
    "train_iters": 200,          # number of PPO update cycles ("epochs")
    "steps_per_iter": 384,       # environment steps collected per update (4 episodes)
    "update_epochs": 10,         # gradient passes per collected batch
    "minibatch_size": 64,
    "entropy_coef": 0.01,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,           # stop epoch updates early if KL exceeds this
    "seed": 0,
}

LOG_DIR = "logs"
MODEL_DIR = "models"
PLOT_DIR = "plots"
