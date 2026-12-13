# Fixes made to the project (October 2026)

1. **Action sign bug (environment.py, pages/3_Policy_Audit_Explorer.py).** The environment cooled for positive
   actions, while the baselines, the auditor fallback and the documentation assumed -1 = cooling. Baselines were
   therefore heating a hot room. Now `cooling_effect = action * gain` (action < 0 cools, > 0 heats).
2. **Observation scaling (environment.py).** Indoor/outdoor temperature and price are now scaled to roughly
   [-1, 1]; before, raw values (~23, ~30) saturated the tanh network.
3. **Training option (train.py).** `python train.py --no-audit` trains without the auditor in the loop
   (the configuration that worked best). Default seed changed to 0 to match the paper.
4. **experiments.py (new).** Trains N seeds with/without auditor in the loop, evaluates with auditor on/off
   on 10 shared days plus a shifted-weather profile, and writes logs/multiseed_*.csv and logs/baseline_results.csv.
   Run: `python experiments.py 0 1 2 3 4`
5. **compare_controllers / logs.** logs/comparison_*.csv regenerated with the corrected code.

Note: models/ppo_hvac_agent.npz is the seed-0 deployment-only agent (a healthy seed). Seed 3 fails; see the paper.
Real-weather page (pages/6) uses the Open-Meteo API and was not re-run here (no network access).
