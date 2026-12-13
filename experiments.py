"""Multi-seed experiments: trains PPO with and without the auditor, then evaluates
all controllers on the same simulated days. Run: python experiments.py"""
import numpy as np, pandas as pd, copy, os, sys
import policy_audit as pa
from config import PPO, BUILDING, LOG_DIR
from environment import BuildingEnv
from feedback_buffer import FeedbackBuffer
from ppo_numpy import PPOAgent, compute_gae
from train import collect_rollout
from sim_runner import run_drl_policy, run_baseline_policy, summarize
import sim_runner
from baseline_controllers import ThermostatController, ScheduledController

class NoAudit(pa.PolicyAuditor):
    """Passes every proposal through unchanged (labels are still computed for logging)."""
    def audit(self, env, a):
        r = super().audit(env, a)
        return pa.AuditResult(r.label, pa.AuditDecision.KEEP, r.raw_action, r.raw_action, r.predicted_temp, r.reason)

def train_agent(seed, auditor_cls, iters=None):
    cfg = dict(PPO); cfg["seed"] = seed
    np.random.seed(seed)
    env = BuildingEnv(seed=seed); aud = auditor_cls()
    agent = PPOAgent(obs_dim=env.obs_dim, cfg=cfg, seed=seed)
    hist = []
    for it in range(1, (iters or cfg["train_iters"]) + 1):
        buf = FeedbackBuffer()
        last_v, eprs = collect_rollout(env, agent, aud, buf, cfg["steps_per_iter"])
        S, A, R, D, LP, V = buf.as_arrays()
        adv, ret = compute_gae(R, V, D, last_v, cfg["gamma"], cfg["gae_lambda"])
        st = agent.update(S, A, LP, adv, ret)
        sm = buf.audit_summary()
        hist.append(dict(iteration=it, reward=float(np.mean(eprs)) if eprs else float(R.sum()),
                         kl=st["approx_kl"], good=sm["GOOD"], wasteful=sm["WASTEFUL"], risky=sm["RISKY"]))
    return agent, pd.DataFrame(hist)

def evaluate(agent, auditor_cls, seeds, series=None):
    old = sim_runner.PolicyAuditor; sim_runner.PolicyAuditor = auditor_cls
    out = []
    for sd in seeds:
        env = BuildingEnv(seed=sd, outdoor_temp_series=series)
        out.append(summarize(run_drl_policy(agent, seed=sd, deterministic=True, env=env)))
    sim_runner.PolicyAuditor = old
    return pd.DataFrame(out)

if __name__ == "__main__":
    train_seeds = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4]
    eval_seeds = list(range(1000, 1010))
    t = np.arange(96) / 96
    stress = 25.6 + 5.2 * np.sin(2 * np.pi * (t - 0.375))  # 20.4-30.8 C profile, synthetic approximation
    rows, curves = [], []
    for ts in train_seeds:
        for name, cls in [("PPO + Audit", pa.PolicyAuditor), ("PPO (no audit)", NoAudit)]:
            agent, h = train_agent(ts, cls); h["train_seed"] = ts; h["variant"] = name; curves.append(h)
            for eval_name, series in [("synthetic", None), ("shifted-weather", stress)]:
                for exec_name, ecls in [("audit on", pa.PolicyAuditor), ("audit off", NoAudit)]:
                    df = evaluate(agent, ecls, eval_seeds, series)
                    r = df.mean(numeric_only=True).to_dict()
                    r.update(train_seed=ts, trained_with=name, executed=exec_name, weather=eval_name)
                    rows.append(r)
            print("done", ts, name, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(LOG_DIR, "multiseed_results.csv"), index=False)
    pd.concat(curves).to_csv(os.path.join(LOG_DIR, "multiseed_training_curves.csv"), index=False)
    # baselines
    b = []
    for sd in eval_seeds:
        for ctrl in (ThermostatController(), ScheduledController()):
            for wname, series in [("synthetic", None), ("shifted-weather", stress)]:
                env = BuildingEnv(seed=sd, outdoor_temp_series=series)
                s = summarize(run_baseline_policy(ctrl, seed=sd, env=env)); s.update(controller=ctrl.name, weather=wname, day=sd); b.append(s)
    pd.DataFrame(b).to_csv(os.path.join(LOG_DIR, "baseline_results.csv"), index=False)
    print("saved")
