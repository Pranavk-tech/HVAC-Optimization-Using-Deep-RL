"""
DRL CONTROLLER block from the diagram — a self-contained PPO implementation
written in pure NumPy (no PyTorch / Stable-Baselines3 required). This keeps
the project lightweight to install while still being a real, learning PPO
agent with a Gaussian policy, GAE advantage estimation, and the standard
clipped surrogate objective.
"""

import numpy as np


def _init_layer(n_in, n_out, rng):
    limit = np.sqrt(6.0 / (n_in + n_out))
    W = rng.uniform(-limit, limit, size=(n_in, n_out)).astype(np.float32)
    b = np.zeros(n_out, dtype=np.float32)
    return W, b


class AdamOptimizer:
    def __init__(self, params_shapes, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [np.zeros(s, dtype=np.float32) for s in params_shapes]
        self.v = [np.zeros(s, dtype=np.float32) for s in params_shapes]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        updated = []
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p = p - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            updated.append(p)
        return updated


class MLP:
    """Single hidden layer MLP: Linear -> tanh -> Linear."""

    def __init__(self, n_in, n_hidden, n_out, rng, lr):
        self.W1, self.b1 = _init_layer(n_in, n_hidden, rng)
        self.W2, self.b2 = _init_layer(n_hidden, n_out, rng)
        self.opt = AdamOptimizer(
            [self.W1.shape, self.b1.shape, self.W2.shape, self.b2.shape], lr=lr
        )

    def forward(self, x):
        """x: (batch, n_in) -> returns output (batch, n_out) and cache for backward."""
        z1 = x @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        cache = (x, z1, a1)
        return z2, cache

    def backward(self, d_out, cache, max_grad_norm=None):
        """d_out: gradient of loss w.r.t. network output (batch, n_out)."""
        x, z1, a1 = cache
        batch = x.shape[0]

        dW2 = a1.T @ d_out / batch
        db2 = d_out.mean(axis=0)

        da1 = d_out @ self.W2.T
        dz1 = da1 * (1 - a1 ** 2)  # tanh derivative

        dW1 = x.T @ dz1 / batch
        db1 = dz1.mean(axis=0)

        grads = [dW1, db1, dW2, db2]
        if max_grad_norm is not None:
            total_norm = np.sqrt(sum((g ** 2).sum() for g in grads))
            if total_norm > max_grad_norm:
                scale = max_grad_norm / (total_norm + 1e-8)
                grads = [g * scale for g in grads]

        params = [self.W1, self.b1, self.W2, self.b2]
        self.W1, self.b1, self.W2, self.b2 = self.opt.step(params, grads)

    def __call__(self, x):
        out, _ = self.forward(x)
        return out


class GaussianPolicy:
    """Policy network outputting a Gaussian mean; log_std is a learned global scalar."""

    def __init__(self, obs_dim, hidden, rng, lr):
        self.net = MLP(obs_dim, hidden, 1, rng, lr)
        self.log_std = np.array([-0.5], dtype=np.float32)  # start with modest exploration
        self.log_std_lr = lr

    def forward(self, obs):
        mean, cache = self.net.forward(obs)
        return mean.squeeze(-1), cache

    def act(self, obs, rng):
        obs = obs.reshape(1, -1)
        mean, _ = self.forward(obs)
        std = np.exp(self.log_std)
        action = mean + std * rng.normal(size=mean.shape)
        log_prob = self._log_prob(action, mean, std)
        return float(action[0]), float(log_prob[0]), float(mean[0])

    def _log_prob(self, action, mean, std):
        var = std ** 2
        return -0.5 * ((action - mean) ** 2) / var - np.log(std) - 0.5 * np.log(2 * np.pi)

    def update(self, obs, actions, old_log_probs, advantages, clip_ratio, entropy_coef, max_grad_norm):
        mean, cache = self.forward(obs)
        std = np.exp(self.log_std)
        new_log_probs = self._log_prob(actions, mean, std)

        ratio = np.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = np.clip(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantages
        # policy_loss = -mean(min(surr1, surr2))  -> we need gradient w.r.t mean & log_std

        use_surr1 = surr1 <= surr2  # where min picks surr1 (unclipped) branch
        n = obs.shape[0]

        # d(loss)/d(new_log_prob): loss = -mean(min(ratio*adv, clip(ratio)*adv))
        # d(ratio*adv)/d(new_log_prob) = ratio*adv   (since d ratio/d logprob = ratio)
        d_logprob = np.where(use_surr1, ratio * advantages, 0.0)  # clipped branch has ~0 grad wrt logprob
        d_logprob = -d_logprob / n  # negative because we minimize -objective

        entropy = (self.log_std + 0.5 * np.log(2 * np.pi * np.e)).sum()
        entropy_grad_log_std = 1.0  # d entropy / d log_std

        # d new_log_prob / d mean = (action - mean)/std^2
        d_mean_from_logprob = d_logprob * ((actions - mean) / (std ** 2))
        d_out = d_mean_from_logprob.reshape(-1, 1)

        self.net.backward(d_out, cache, max_grad_norm=max_grad_norm)

        # log_std gradient: d new_log_prob/d log_std = ((a-mean)^2/std^2) - 1
        d_logstd_from_logprob = (d_logprob * (((actions - mean) ** 2) / (std ** 2) - 1)).sum()
        d_logstd = d_logstd_from_logprob - entropy_coef * entropy_grad_log_std
        self.log_std = self.log_std - self.log_std_lr * d_logstd
        self.log_std = np.clip(self.log_std, -2.0, 0.5)  # keep exploration sane

        approx_kl = float(np.mean(old_log_probs - new_log_probs))
        policy_loss = float(-np.mean(np.minimum(surr1, surr2)))
        return policy_loss, approx_kl


class ValueNetwork:
    def __init__(self, obs_dim, hidden, rng, lr):
        self.net = MLP(obs_dim, hidden, 1, rng, lr)

    def forward(self, obs):
        v, cache = self.net.forward(obs)
        return v.squeeze(-1), cache

    def __call__(self, obs):
        v, _ = self.forward(obs.reshape(1, -1) if obs.ndim == 1 else obs)
        return v

    def update(self, obs, returns, max_grad_norm):
        pred, cache = self.forward(obs)
        n = obs.shape[0]
        d_out = (2.0 / n) * (pred - returns)
        d_out = d_out.reshape(-1, 1)
        self.net.backward(d_out, cache, max_grad_norm=max_grad_norm)
        loss = float(np.mean((pred - returns) ** 2))
        return loss


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """Generalized Advantage Estimation."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    values_ext = np.append(values, last_value)
    for t in reversed(range(n)):
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * values_ext[t + 1] * mask - values_ext[t]
        last_gae = delta + gamma * lam * mask * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class PPOAgent:
    """Wraps policy + value networks and exposes act()/update() for the training loop."""

    def __init__(self, obs_dim, cfg, seed=42):
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.policy = GaussianPolicy(obs_dim, cfg["hidden_size"], self.rng, cfg["policy_lr"])
        self.value = ValueNetwork(obs_dim, cfg["hidden_size"], self.rng, cfg["value_lr"])

    def act(self, obs):
        action, log_prob, mean = self.policy.act(obs, self.rng)
        value = float(self.value(obs)[0])
        return action, log_prob, value, mean

    def update(self, states, actions, old_log_probs, advantages, returns):
        cfg = self.cfg
        n = len(states)
        idx = np.arange(n)
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        target_kl = cfg.get("target_kl", None)
        policy_losses, value_losses, kls = [], [], []
        for _ in range(cfg["update_epochs"]):
            self.rng.shuffle(idx)
            epoch_kls = []
            for start in range(0, n, cfg["minibatch_size"]):
                mb = idx[start:start + cfg["minibatch_size"]]
                if len(mb) == 0:
                    continue
                p_loss, kl = self.policy.update(
                    states[mb], actions[mb], old_log_probs[mb], adv_norm[mb],
                    cfg["clip_ratio"], cfg["entropy_coef"], cfg["max_grad_norm"],
                )
                v_loss = self.value.update(states[mb], returns[mb], cfg["max_grad_norm"])
                policy_losses.append(p_loss)
                value_losses.append(v_loss)
                kls.append(kl)
                epoch_kls.append(abs(kl))
            # Early-stop across epochs if the policy is moving too fast (keeps
            # the PPO update trust-region honest and prevents blow-ups).
            if target_kl is not None and np.mean(epoch_kls) > target_kl:
                break

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "approx_kl": float(np.mean(kls)),
            "std": float(np.exp(self.policy.log_std[0])),
        }

    def save(self, path):
        np.savez(
            path,
            W1p=self.policy.net.W1, b1p=self.policy.net.b1,
            W2p=self.policy.net.W2, b2p=self.policy.net.b2,
            log_std=self.policy.log_std,
            W1v=self.value.net.W1, b1v=self.value.net.b1,
            W2v=self.value.net.W2, b2v=self.value.net.b2,
        )

    def load(self, path):
        data = np.load(path)
        self.policy.net.W1, self.policy.net.b1 = data["W1p"], data["b1p"]
        self.policy.net.W2, self.policy.net.b2 = data["W2p"], data["b2p"]
        self.policy.log_std = data["log_std"]
        self.value.net.W1, self.value.net.b1 = data["W1v"], data["b1v"]
        self.value.net.W2, self.value.net.b2 = data["W2v"], data["b2v"]
