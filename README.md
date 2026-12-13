# 🏢 DRL-Based HVAC Control with Policy Audit — Full Project + Dashboard

A complete reinforcement-learning system for building energy management,
with a rule-based safety/efficiency **audit layer**, a **baseline comparison**
against conventional controllers, and an interactive **Streamlit dashboard**
for demos and presentations.

```
BUILDING -> SENSOR DATA -> DRL CONTROLLER -> HVAC ACTION -> POLICY AUDIT
   -> (KEEP / CORRECT / OVERRIDE) -> HVAC -> ENERGY + COMFORT -> FEEDBACK
   -> POLICY AUDIT (next cycle) -> back to BUILDING   (closed loop)
```

No PyTorch, no Stable-Baselines3, no GPU needed — PPO is implemented from
scratch in NumPy, so setup is fast on any laptop.

---

## What's in this project

| Component | What it demonstrates |
|---|---|
| **Custom PPO agent** (`ppo_numpy.py`) | A real, from-scratch policy-gradient RL algorithm — not a black-box library call |
| **Physics-based building simulation** (`environment.py`) | Thermal dynamics, occupancy, weather, time-of-use pricing |
| **Policy Audit safety layer** (`policy_audit.py`) | GOOD / WASTEFUL / RISKY classification + KEEP / CORRECT / OVERRIDE logic |
| **Two rule-based baselines** (`baseline_controllers.py`) | A simple thermostat and a scheduled BMS-style controller, for fair comparison |
| **DRL vs Baseline benchmark** (`compare_controllers.py`) | Multi-day, multi-seed comparison — this is your strongest result for faculty |
| **Streamlit dashboard** (`app.py` + `pages/`) | 6-page interactive presentation: overview, live simulation, training analytics, audit explorer, comparison, and methodology |

---

## Quick Start

### Option A — one-click script (easiest)

**Windows:** double-click `run.bat` (or run it from PowerShell/cmd)
**Mac/Linux:** `bash run.sh`

This creates a virtual environment, installs everything, trains the agent
if needed, runs the comparison if needed, and launches the dashboard —
all in one go.

### Option B — manual step by step

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\Activate.ps1
# Mac/Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the DRL agent (~10 seconds)
python train.py

# 4. Benchmark against rule-based baselines (~5 seconds)
python compare_controllers.py

# 5. Launch the dashboard
streamlit run app.py
```

Your browser should open automatically to `http://localhost:8501`. If not,
open that URL manually.

> **PowerShell script execution error?** Run this once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

---

## The Dashboard — 6 pages

1. **Overview** (`app.py`) — architecture diagram, project status, headline metrics
2. **Live Simulation** — run the trained agent through a full day with an
   interactive step-by-step inspector showing sensor data → controller
   decision → audit verdict → measured outcome at every 15-minute step
3. **Training Analytics** — reward curve, audit-label evolution over
   training (the clearest evidence the closed loop works), PPO loss/KL
   diagnostics
4. **Policy Audit Explorer** — a "what-if" tool: manually set an indoor
   temperature and proposed action, see exactly how the audit classifies
   and handles it, with a live gauge visualization
5. **DRL vs Baseline** — head-to-head comparison against a rule-based
   thermostat and a scheduled BMS-style controller across 10 simulated
   days: energy savings, comfort improvement, cost, consistency
6. **How It Works** — the methodology writeup: problem statement, RL
   formulation, why PPO, why the audit layer, and *honest limitations*
   (important to include when presenting to faculty — shows rigor)
7. **Real Weather Simulation** — pick any real city and a real past date;
   fetches the **actual recorded weather** for that day via the free
   [Open-Meteo](https://open-meteo.com) API (no key needed) and runs the
   trained agent (and optionally the baselines) against it. Requires
   internet access when you click "Fetch & Run" — every other page works
   fully offline

---

## Project Structure

```
hvac_drl_project/
├── app.py                        # Streamlit home page
├── pages/
│   ├── 1_Live_Simulation.py
│   ├── 2_Training_Analytics.py
│   ├── 3_Policy_Audit_Explorer.py
│   ├── 4_DRL_vs_Baseline.py
│   ├── 5_How_It_Works.py
│   └── 6_Real_Weather_Simulation.py
├── config.py                     # every tunable parameter, centralized
├── environment.py                # BUILDING + SENSOR DATA: thermal simulation (supports real OR synthetic weather)
├── weather_api.py                # Open-Meteo integration: city geocoding + real historical weather
├── policy_audit.py               # POLICY AUDIT: classification + correction logic
├── baseline_controllers.py       # rule-based comparison controllers
├── feedback_buffer.py            # FEEDBACK: experience storage + CSV export
├── ppo_numpy.py                  # DRL CONTROLLER: from-scratch PPO (policy+value nets, GAE)
├── sim_runner.py                 # shared simulation loop used by CLI + dashboard
├── train.py                      # trains the PPO agent (CLI)
├── evaluate.py                   # single-day evaluation + matplotlib plot (CLI)
├── compare_controllers.py        # DRL vs baselines, multi-day benchmark (CLI)
├── run.bat / run.sh              # one-click setup + launch scripts
├── requirements.txt
├── logs/                         # generated: training_history.csv, comparison_summary.csv, etc.
├── models/                       # generated: ppo_hvac_agent.npz
└── plots/                        # generated: evaluation.png
```

---

## How each diagram block maps to code

| Diagram block | File | What it does |
|---|---|---|
| BUILDING / SENSOR DATA | `environment.py` | Simulates indoor/outdoor temp, occupancy, humidity, time-of-use price, thermal dynamics |
| DRL CONTROLLER | `ppo_numpy.py` (`GaussianPolicy`) | Outputs a continuous HVAC action from the current sensor observation |
| HVAC ACTION | `sim_runner.py` / `train.py` | The raw action proposed by the policy before audit |
| POLICY AUDIT | `policy_audit.py` (`PolicyAuditor.audit`) | Predicts the outcome and classifies GOOD / WASTEFUL / RISKY |
| KEEP / CORRECT / OVERRIDE | `policy_audit.py` | Passes the action through unchanged, scales it down, or replaces it with a safe fallback |
| HVAC (execute) | `environment.py` (`BuildingEnv.step`) | Applies the *final* (post-audit) action to the building physics |
| ENERGY + COMFORT | `environment.py` (`step` info dict) | Reports energy_kwh, energy_cost, comfort_violation |
| FEEDBACK | `feedback_buffer.py` | Stores (state, action, result, audit label) and exports to CSV |
| Closed loop | `ppo_numpy.py` (`compute_gae`, `PPOAgent.update`) | Uses stored feedback to update the policy via clipped PPO |

---

## Results you can expect (from actual test runs)

After training (~200 iterations, ~5-10 seconds) and running the comparison
(10 simulated days each):

| Controller | Avg. Daily Energy | Avg. Daily Cost | Comfort Violation |
|---|---|---|---|
| **DRL + Policy Audit** | ~33 kWh | ~$6.00 | ~8 °·steps |
| Rule-Based Thermostat | ~116 kWh | ~$22.40 | ~1430 °·steps |
| Scheduled Thermostat (BMS-style) | ~97 kWh | ~$20.50 | ~1040 °·steps |

The DRL controller uses roughly **3.5× less energy** and achieves
**dramatically fewer comfort violations** than both conventional baselines —
this is the headline result for a presentation. (Exact numbers vary slightly
run to run due to randomized weather/occupancy seeds.)

---

## Data Sources — what's real vs. synthetic

| Data | Source |
|---|---|
| Outdoor temperature, humidity (pages 1-6 except Real Weather page) | **Synthetic** — sine-wave formulas in `environment.py`, no real dataset |
| Occupancy | **Synthetic** — hand-coded office schedule rule |
| Electricity price | **Synthetic** — configurable time-of-use rule in `config.py` |
| Outdoor temperature, humidity (**Real Weather Simulation page only**) | **Real** — actual recorded historical weather via the [Open-Meteo Archive API](https://open-meteo.com), for whatever city/date you pick |
| Building thermal response (indoor temp) | **Simulated physics** — a simplified single-zone RC-style model, not calibrated against EnergyPlus or a real building |

Be upfront about this when presenting: outside of the Real Weather page, this
is a **simulation-only** project, not one trained or evaluated on a public
dataset. This is stated explicitly on the "How It Works" page as well.

---

## Tuning

Everything is centralized in `config.py`:
- `BUILDING` — thermal physics, comfort band, HVAC power, episode length
- `PRICE_OFF_PEAK` / `PRICE_MID_PEAK` / `PRICE_ON_PEAK` — time-of-use pricing
- `REWARD` — weights on energy cost vs comfort violation vs action smoothness
- `AUDIT` — thresholds for WASTEFUL / RISKY classification and the safe override magnitude
- `PPO` — network size, learning rates, batch sizes, training length

After changing `config.py`, rerun `python train.py` and
`python compare_controllers.py`, then refresh the dashboard.

---

## Troubleshooting

- **Dashboard shows "No trained model found"** → run `python train.py` in a
  terminal (with the venv activated), then refresh the browser page.
- **`ModuleNotFoundError`** → your virtual environment isn't activated, or
  `pip install -r requirements.txt` didn't finish — rerun both.
- **PowerShell blocks venv activation** → run
  `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.
- **Training reward unstable** → lower `policy_lr`/`value_lr` in `config.py`;
  the `target_kl` early-stop already guards against most instability.
- **Streamlit opens but pages show stale data** → click the "🔄 Run
  Simulation" button on the Live Simulation page, or rerun the CLI scripts
  and refresh.
"# HVAC-Optimization-Using-Deep-RL" 
