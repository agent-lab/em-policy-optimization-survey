"""
Maximum a Posteriori Policy Optimization (MPO)
==============================================
Single-file PyTorch implementation of MPO, an Expectation-Maximization style
off-policy actor-critic algorithm for continuous control. Works with modern
Gymnasium MuJoCo environments such as HalfCheetah-v4.

References
---------
  Abdolmaleki et al. 2018, "Maximum a Posteriori Policy Optimisation"        (arXiv:1806.06920)
  Abdolmaleki et al. 2018, "Relative Entropy Regularized Policy Iteration"   (arXiv:1812.02256)

Each learning iteration performs three steps:

  1. Policy evaluation (the critic / "M-step prerequisite"):
       fit Q_phi(s, a) with 1-step TD using target networks.

  2. E-step (build a non-parametric, reweighted "variational" policy q):
       For a batch of states, sample M actions a_ij from the *target* policy and
       score them with the *target* critic. Solve the temperature dual
           g(eta) = eta * eps + eta * mean_i log( (1/M) sum_j exp(Q(s_i, a_ij) / eta) )
       for eta > 0. The optimal q is the per-state softmax reweighting of the
       sampled actions:
           w_ij = softmax_j( Q(s_i, a_ij) / eta ).

  3. M-step (fit the parametric Gaussian policy to q):
       Weighted maximum likelihood,  max_theta sum_ij w_ij log pi_theta(a_ij | s_i),
       subject to *decoupled* KL trust regions on the policy mean and covariance,
       KL(pi_old || pi_theta) <= eps_mean / eps_std, enforced with Lagrange
       multipliers alpha_mean, alpha_std via dual gradient ascent.

The decoupling, the cross-detach pattern between the policy loss / KL penalty /
dual losses, and the KL direction (old || new) are the subtle parts; see the
inline notes in MPO.update_actor.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal, kl_divergence

import gymnasium as gym

try:
    import wandb
except ImportError:  # wandb is optional
    wandb = None


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    # environment / run
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    device: str = "auto"               # auto | cpu | cuda | mps
    total_steps: int = 1_000_000

    # data collection / optimization schedule
    start_steps: int = 10_000          # uniform-random warmup steps before learning
    updates_per_step: int = 1          # gradient updates per environment step
    batch_size: int = 256
    replay_size: int = 1_000_000
    gamma: float = 0.99

    # E-step (temperature dual)
    action_samples: int = 20           # M: actions sampled per state from target policy
    dual_epsilon: float = 0.1          # eps: E-step KL bound (controls weighting sharpness)
    fixed_temperature: float = 0.0     # > 0: hold eta at this value instead of solving its dual
    adv_norm: str = "none"             # none | group: z-score Q over each state's M samples (TPO-style)
    top_k_fraction: float = 1.0        # keep each state's top fraction of the M samples (V-MPO-style)

    # M-step (decoupled KL trust region)
    epsilon_mean: float = 1e-3         # eps_mean: trust region on the policy mean
    epsilon_std: float = 1e-6          # eps_std:  trust region on the policy covariance

    # critic — Q-Retrace(lambda) target over sequences
    critic_next_samples: int = 20      # action samples for the E_pi[Q(s')] bootstrap term
    retrace_seq_len: int = 8           # sequence length for Retrace; 1 == 1-step expected-SARSA TD
    retrace_lambda: float = 0.95       # Retrace trace-decay (c_t = lambda*min(1, pi/mu))

    # learning rates
    policy_lr: float = 3e-4
    critic_lr: float = 3e-4
    dual_lr: float = 1e-2              # eta / alpha optimizer (faster than the nets)

    # dual variable initial values (raw, i.e. pre-softplus)
    init_log_temperature: float = 1.0
    init_log_alpha_mean: float = 1.0
    init_log_alpha_std: float = 10.0   # constrain the covariance hard from the start

    # target networks
    target_update_period: int = 200    # hard copy every N gradient updates
    critic_target_update_period: int = 0   # > 0: the critic target on its own period (default: the same)
    policy_adam_beta1: float = 0.9     # Adam momentum of the policy optimizer

    # optimization details
    grad_clip: float = 40.0            # global grad-norm clip for the nets (0 disables)
    obs_norm: bool = True              # running observation normalization (big lever on MuJoCo)
    obs_clip: float = 5.0              # clip normalized observations to +/- this

    # network architecture
    policy_hidden: Tuple[int, ...] = (256, 256, 256)
    critic_hidden: Tuple[int, ...] = (512, 512, 256)
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    init_std: float = 0.5

    # evaluation
    eval_interval: int = 25_000
    eval_episodes: int = 5

    # logging
    log_interval: int = 1_000
    track: bool = False
    wandb_project: str = "mpo-halfcheetah"
    wandb_entity: Optional[str] = None
    wandb_mode: str = "online"         # online | offline | disabled
    run_name: Optional[str] = None     # default: mpo-<env>-s<seed>-<timestamp>
    wandb_group: Optional[str] = None  # default: mpo-<env> (groups seeds/runs together)
    wandb_job_type: Optional[str] = None
    wandb_tags: str = ""               # comma-separated

    # checkpointing
    save_path: str = ""                # if non-empty, save the policy/critic here at the end


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")    # skip MPS by default (op coverage / numerics)
    return torch.device(name)


def softplus_positive(x: torch.Tensor) -> torch.Tensor:
    """Map a real-valued dual parameter to a strictly positive value."""
    return F.softplus(x) + 1e-8


def make_torso(in_dim: int, hidden: Tuple[int, ...]) -> Tuple[nn.Sequential, int]:
    """LayerNorm + ELU MLP torso (both are load-bearing for MPO on MuJoCo)."""
    layers = []
    last = in_dim
    for h in hidden:
        layers.append(nn.Linear(last, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.ELU())
        last = h
    return nn.Sequential(*layers), last


class RunningMeanStd:
    """Welford running mean/std for observation normalization. Stats are kept in
    numpy and mirrored to cached torch tensors for in-graph normalization. When
    disabled it is the identity (paper-faithful raw observations)."""

    def __init__(self, dim: int, device: torch.device, clip: float = 5.0, enabled: bool = True):
        self.enabled = enabled
        self.clip = clip
        self.device = device
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4
        self._sync()

    def _sync(self) -> None:
        self._mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=self.device)
        self._std_t = torch.as_tensor(np.sqrt(self.var) + 1e-8, dtype=torch.float32, device=self.device)

    def update(self, x: np.ndarray) -> None:
        if not self.enabled:
            return
        x = np.asarray(x, dtype=np.float64)
        batch_mean, batch_var, batch_count = x.mean(0), x.var(0), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        self.var = (m_a + m_b + delta ** 2 * self.count * batch_count / total) / total
        self.count = total
        self._sync()

    def normalize(self, obs_t: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return obs_t
        return ((obs_t - self._mean_t) / self._std_t).clamp(-self.clip, self.clip)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]
        self._sync()


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class GaussianPolicy(nn.Module):
    """State-dependent diagonal Gaussian with a *linear* mean (no tanh squashing,
    which is known to destabilize EM-style methods like MPO)."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: Config):
        super().__init__()
        self.torso, last = make_torso(obs_dim, cfg.policy_hidden)
        self.mean_head = nn.Linear(last, act_dim)
        self.log_std_head = nn.Linear(last, act_dim)
        self.log_std_min = cfg.log_std_min
        self.log_std_max = cfg.log_std_max

        # Small output init: start near the center of the action range with std ~ init_std.
        nn.init.uniform_(self.mean_head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.uniform_(self.log_std_head.weight, -1e-3, 1e-3)
        nn.init.constant_(self.log_std_head.bias, math.log(cfg.init_std))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.torso(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std.exp()

    def distribution(self, obs: torch.Tensor) -> Independent:
        mean, std = self.forward(obs)
        return Independent(Normal(mean, std), 1)


class Critic(nn.Module):
    """State-action value function Q(s, a)."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: Config):
        super().__init__()
        self.torso, last = make_torso(obs_dim + act_dim, cfg.critic_hidden)
        self.q_head = nn.Linear(last, 1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        return self.q_head(self.torso(x)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Replay buffer
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    """Episode-based FIFO replay (needed for Retrace, which is computed over sequences).
    Stores whole episodes plus the behavior log-prob log mu(a_t|x_t) of each action."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.eps: list = []     # list of episode dicts (None once evicted)
        self.head = 0           # active episodes are eps[head:]
        self.n = 0              # transitions in active episodes

    def add_episode(self, obs, actions, rewards, next_obs, beh_logp, terminated) -> None:
        L = len(rewards)
        term = np.zeros(L, np.float32)
        if terminated:
            term[L - 1] = 1.0   # bootstrap only on a true terminal, never on truncation
        self.eps.append(dict(obs=obs, actions=actions, rewards=rewards, next_obs=next_obs,
                             beh_logp=beh_logp, terminated=term, L=L))
        self.n += L
        while self.n > self.capacity and (len(self.eps) - self.head) > 1:
            self.n -= self.eps[self.head]["L"]
            self.eps[self.head] = None
            self.head += 1
        if self.head > 100_000:          # occasional compaction
            self.eps = self.eps[self.head:]
            self.head = 0

    @property
    def size(self) -> int:
        return self.n

    def _rand_ep(self):
        return self.eps[np.random.randint(self.head, len(self.eps))]

    def sample_windows(self, n_windows: int, L: int):
        """n_windows contiguous within-episode windows of length L (for Retrace)."""
        if len(self.eps) - self.head == 0:
            return None
        obs = np.empty((n_windows, L, self.obs_dim), np.float32)
        nxt = np.empty((n_windows, L, self.obs_dim), np.float32)
        act = np.empty((n_windows, L, self.act_dim), np.float32)
        rew = np.empty((n_windows, L), np.float32)
        term = np.empty((n_windows, L), np.float32)
        blp = np.empty((n_windows, L), np.float32)
        got, tries = 0, 0
        while got < n_windows and tries < n_windows * 50:
            tries += 1
            ep = self._rand_ep()
            if ep is None or ep["L"] < L:
                continue
            o = np.random.randint(0, ep["L"] - L + 1)
            sl = slice(o, o + L)
            obs[got] = ep["obs"][sl]; nxt[got] = ep["next_obs"][sl]; act[got] = ep["actions"][sl]
            rew[got] = ep["rewards"][sl]; term[got] = ep["terminated"][sl]; blp[got] = ep["beh_logp"][sl]
            got += 1
        if got == 0:
            return None
        s = slice(0, got)
        t = lambda x: torch.as_tensor(x[s], device=self.device)
        return dict(obs=t(obs), next_obs=t(nxt), actions=t(act),
                    rewards=t(rew), terminated=t(term), beh_logp=t(blp))

    def sample_states(self, batch_size: int):
        """A batch of single observations (for the actor E/M-step)."""
        if len(self.eps) - self.head == 0:
            return None
        out = np.empty((batch_size, self.obs_dim), np.float32)
        for b in range(batch_size):
            ep = self._rand_ep()
            out[b] = ep["obs"][np.random.randint(0, ep["L"])]
        return torch.as_tensor(out, device=self.device)


# --------------------------------------------------------------------------- #
# MPO agent
# --------------------------------------------------------------------------- #
class MPO:
    def __init__(self, obs_dim, act_dim, action_low, action_high, cfg: Config, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.act_dim = act_dim
        self.action_low_np = np.asarray(action_low, dtype=np.float32)
        self.action_high_np = np.asarray(action_high, dtype=np.float32)
        self.action_low_t = torch.as_tensor(self.action_low_np, device=device)
        self.action_high_t = torch.as_tensor(self.action_high_np, device=device)
        self.obs_rms = RunningMeanStd(obs_dim, device, clip=cfg.obs_clip, enabled=cfg.obs_norm)

        # online + target networks
        self.policy = GaussianPolicy(obs_dim, act_dim, cfg).to(device)
        self.policy_target = GaussianPolicy(obs_dim, act_dim, cfg).to(device)
        self.policy_target.load_state_dict(self.policy.state_dict())
        self.critic = Critic(obs_dim, act_dim, cfg).to(device)
        self.critic_target = Critic(obs_dim, act_dim, cfg).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.policy_target.parameters():
            p.requires_grad_(False)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        # dual variables (optimized in log-space, mapped positive via softplus)
        self.log_temperature = nn.Parameter(torch.tensor(float(cfg.init_log_temperature), device=device))
        self.log_alpha_mean = nn.Parameter(torch.tensor(float(cfg.init_log_alpha_mean), device=device))
        self.log_alpha_std = nn.Parameter(torch.tensor(float(cfg.init_log_alpha_std), device=device))

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.policy_lr,
                                           betas=(cfg.policy_adam_beta1, 0.999))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.dual_opt = torch.optim.Adam(
            [self.log_temperature, self.log_alpha_mean, self.log_alpha_std], lr=cfg.dual_lr
        )
        self.num_updates = 0

    # --- acting ---------------------------------------------------------- #
    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        obs_t = self.obs_rms.normalize(obs_t)
        mean, std = self.policy(obs_t)
        action = mean if deterministic else Normal(mean, std).sample()
        action = action.squeeze(0).cpu().numpy()
        return np.clip(action, self.action_low_np, self.action_high_np)

    @torch.no_grad()
    def act_with_logp(self, obs: np.ndarray):
        """Sample an action and return (clipped_action, log mu(a|s)) for Retrace.
        The behavior log-prob is the Gaussian density at the (clipped) executed action."""
        obs_t = self.obs_rms.normalize(
            torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        mean, std = self.policy(obs_t)
        dist = Normal(mean, std)
        action = torch.clamp(dist.sample(), self.action_low_t, self.action_high_t)
        logp = float(dist.log_prob(action).sum(-1).item())
        return action.squeeze(0).cpu().numpy(), logp

    # --- critic (Q-Retrace policy evaluation over sequences) ------------- #
    def update_critic(self, w: dict) -> dict:
        """Q-Retrace(lambda) target (Munos et al. 2016) over length-L windows:
            Q^ret_t = r_t + gamma*(1-term_t)*( E_{a'~pi}[Q(s_{t+1},a')]
                                               + c_{t+1} (Q^ret_{t+1} - Q(s_{t+1},a_{t+1})) )
        with c_t = lambda*min(1, pi_target(a_t|s_t)/mu(a_t|s_t)). The last position only
        bootstraps (no correction). L=1 reduces to 1-step expected-SARSA TD."""
        cfg = self.cfg
        gamma = cfg.gamma                                  # discount; sets the effective horizon 1/(1-gamma)
        # Normalize observations with running stats (same transform the policy/critic always see).
        obs = self.obs_rms.normalize(w["obs"])            # (B, L, obs_dim)  states s_t along each window
        next_obs = self.obs_rms.normalize(w["next_obs"])  # (B, L, obs_dim)  successor states s_{t+1}
        actions = w["actions"]                            # (B, L, act_dim)  the actions actually taken
        # rewards r_t, terminal flags, and behavior log-prob log mu(a_t|s_t) recorded at collection time.
        rewards, terminated, beh_logp = w["rewards"], w["terminated"], w["beh_logp"]  # (B, L)
        B, L = rewards.shape                               # B independent windows, each of length L

        # The whole Retrace target is a fixed regression target -> compute under no_grad on the
        # TARGET networks (Q^ret evaluates the *target* policy pi using the *target* critic).
        with torch.no_grad():
            # Trace coefficient c_t = lambda * min(1, pi_target(a_t|s_t) / mu(a_t|s_t)).
            # The clipped importance ratio is what makes Retrace safe & low-variance off-policy:
            # when the target policy diverges from the behavior policy, c shrinks and cuts the trace.
            pi_logp = self.policy_target.distribution(obs).log_prob(actions)          # log pi(a_t|s_t), (B, L)
            c = cfg.retrace_lambda * torch.exp(pi_logp - beh_logp).clamp(max=1.0)     # min(1, pi/mu)*lambda, (B, L)
            # Q(s_t, a_t) under the target critic -- used in the Retrace correction term below.
            q_sa = self.critic_target(obs, actions)                                   # (B, L)
            # Expected next-state value E_{a'~pi_target}[Q(s_{t+1}, a')]: the on-policy bootstrap.
            # Continuous actions -> Monte-Carlo it with K samples from the target policy and average.
            K = cfg.critic_next_samples
            next_dist = self.policy_target.distribution(next_obs)
            # Clip sampled a' to the action box so Q is queried on the same support it is trained on.
            next_a = torch.clamp(next_dist.sample((K,)), self.action_low_t, self.action_high_t)  # (K,B,L,A)
            next_obs_e = next_obs.unsqueeze(0).expand(K, -1, -1, -1)                  # (K, B, L, O)
            eq_next = self.critic_target(next_obs_e, next_a).mean(0)                  # E_pi[Q(s',.)], (B, L)
            # Backward Retrace recursion (Munos et al. 2016):
            #   Q^ret_t = r_t + gamma*(1-term)*( E_pi[Q(s_{t+1})] + c_{t+1}*(Q^ret_{t+1} - Q(s_{t+1},a_{t+1})) ).
            # The correction term propagates future TD error, damped by the product of traces.
            G = torch.zeros(B, L, device=self.device)
            # Last step of the window: bootstrap only (no observed a_{t+1} inside the window to correct with).
            # (1 - terminated) zeros the bootstrap on a true terminal; truncation keeps it (handled upstream).
            G[:, L - 1] = rewards[:, L - 1] + gamma * (1.0 - terminated[:, L - 1]) * eq_next[:, L - 1]
            for t in range(L - 2, -1, -1):                 # fill earlier steps using the already-computed G_{t+1}
                # Retrace correction = c_{t+1} * (Q^ret_{t+1} - Q(s_{t+1}, a_{t+1})): off-policy-corrected TD residual.
                correction = c[:, t + 1] * (G[:, t + 1] - q_sa[:, t + 1])
                G[:, t] = rewards[:, t] + gamma * (1.0 - terminated[:, t]) * (eq_next[:, t] + correction)

        # Policy-evaluation regression: pull the ONLINE critic Q_phi(s_t,a_t) toward the Retrace target.
        q = self.critic(obs, actions)                                                # online Q, (B, L)
        critic_loss = F.mse_loss(q, G)                                               # 0.5||Q - Q^ret||^2 (MSE)
        self.critic_opt.zero_grad(set_to_none=True)                                  # clear stale grads
        critic_loss.backward()                                                       # d loss / d phi
        if cfg.grad_clip > 0:                                                        # optional global-norm clip
            nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
        self.critic_opt.step()                                                       # Adam step on the critic
        return {
            "critic_loss": critic_loss.item(),
            "q_mean": q.mean().item(),                                               # diagnostic: predicted values
            "target_q_mean": G.mean().item(),                                        # diagnostic: Retrace targets
        }

    # --- actor (E-step + M-step) ----------------------------------------- #
    def update_actor(self, obs) -> dict:
        cfg = self.cfg
        M = cfg.action_samples                              # # of actions sampled per state to approximate E_a[.]
        B = obs.shape[0]                                    # number of states in this actor batch
        obs = self.obs_rms.normalize(obs)                   # same input transform the nets always see

        # ============================ E-step ============================ #
        # MPO frames policy improvement as EM. The E-step computes a *non-parametric*
        # improved policy q(a|s) ∝ pi_old(a|s) * exp(Q(s,a)/eta) (Abdolmaleki 2018, eq. 4),
        # i.e. the current policy reweighted toward high-Q actions. eta is a Lagrange
        # multiplier on a hard KL bound E_s[KL(q||pi_old)] <= dual_epsilon; we solve its
        # convex dual for eta. Since we only have samples a~pi_old, q reduces to a softmax
        # of Q/eta over those samples. Everything here uses the TARGET nets (the "old" policy
        # pi_old and its critic) and is a constant w.r.t. the online parameters -> no_grad.
        with torch.no_grad():
            target_mean, target_std = self.policy_target(obs)            # pi_old params, (B, act_dim)
            target_dist = Independent(Normal(target_mean, target_std), 1)  # pi_old = N(mu_old, diag sigma_old)
            actions = target_dist.sample((M,))                          # a_ij ~ pi_old, (M, B, act_dim)
            # Clip to action bounds so Q is queried on the same in-bound support it
            # is trained on (replay stores clipped actions) and the policy can't be
            # pulled out of bounds.
            actions = torch.clamp(actions, self.action_low_t, self.action_high_t)
            obs_e = obs.unsqueeze(0).expand(M, -1, -1)                  # broadcast s to each sampled action, (M,B,O)
            target_q = self.critic_target(obs_e, actions)              # Q_old(s, a_ij), (M, B)

            # E-step scores. A per-state shift leaves the softmax unchanged; dividing by the per-state
            # std also removes the reward scale, so a fixed eta tilts every state alike.
            scores = target_q
            if cfg.adv_norm == "group":
                scores = (target_q - target_q.mean(0)) / (target_q.std(0, unbiased=False) + 1e-8)
            # Top-k: only each state's best k samples get weight, and the same subset feeds the
            # temperature dual (as in V-MPO). k = M keeps everything.
            k = max(1, int(cfg.top_k_fraction * M))
            keep = scores >= torch.topk(scores, k, dim=0).values[-1]   # (M, B), ties kept
            n_keep = keep.sum(0).float()                               # (B,)

        if cfg.fixed_temperature > 0:
            temperature = torch.tensor(cfg.fixed_temperature, device=self.device)
        else:
            temperature = softplus_positive(self.log_temperature)      # eta > 0 (softplus keeps it positive)

        # Temperature dual g(eta) = eta*eps + eta*mean_s log mean_a exp(Q/eta) (eq. 9). Minimizing
        # over eta sets the sharpness of the reweighting so that KL(q||pi_old) ~= dual_epsilon:
        # small eta -> peaky q (greedy), large eta -> near-uniform q (conservative).
        # Dropped samples are -inf, so the mean runs over the kept ones. A fixed eta gets no gradient.
        tempered_q = (scores / temperature).masked_fill(~keep, float("-inf"))  # Q/eta; grad flows to eta only
        temperature_loss = temperature * (
            # logsumexp_a - log k = log mean_a exp(Q/eta); numerically stable (subtracts max internally).
            cfg.dual_epsilon + (torch.logsumexp(tempered_q, dim=0) - torch.log(n_keep)).mean()
        )

        # Non-parametric variational weights w_ij = q(a_ij|s_i): per-state softmax of Q/eta over the
        # kept samples. Detached -> they are fixed regression targets the M-step fits the policy to.
        weights = torch.softmax(tempered_q.detach(), dim=0)            # (M, B), sum_a w = 1

        # ============================ M-step ============================ #
        # Fit the parametric policy pi_theta back onto q by weighted maximum likelihood
        # max_theta sum_ij w_ij log pi_theta(a_ij|s_i), under a trust region KL(pi_old||pi_theta)<=eps.
        online_mean, online_std = self.policy(obs)                     # pi_theta params, (B, act_dim)

        # Decoupling (Abdolmaleki "Relative Entropy Regularized PI", App. C): split the Gaussian
        # update into a mean part and a covariance part so each gets its own trust-region radius
        # (eps_mu can be loose for fast translation while eps_sigma is tiny to preserve exploration).
        #   dist_fixed_std : online mean,  target (fixed) std  -> only the mean carries gradient
        #   dist_fixed_mean: target (fixed) mean, online std   -> only the covariance carries gradient
        dist_fixed_std = Independent(Normal(online_mean, target_std), 1)
        dist_fixed_mean = Independent(Normal(target_mean, online_std), 1)

        logp_mean = dist_fixed_std.log_prob(actions)                   # log pi(a_ij|s) via the mean-only dist, (M,B)
        logp_std = dist_fixed_mean.log_prob(actions)                   # log pi(a_ij|s) via the cov-only dist, (M,B)
        # Weighted MLE: sum over samples (w sums to 1 over M) then mean over states. The minus sign
        # turns the maximization into a loss; this is the E-step's cross-entropy E_q[-log pi_theta].
        policy_loss = -(weights * (logp_mean + logp_std)).sum(dim=0).mean()

        # Decoupled KL, direction KL(pi_old || pi_theta) (matches the trust-region derivation). With the
        # hybrid dists, kl_mean only sees mu_theta and kl_std only sees sigma_theta.
        kl_mean = kl_divergence(target_dist, dist_fixed_std).mean()     # mean-part KL, averaged over states
        kl_std = kl_divergence(target_dist, dist_fixed_mean).mean()     # covariance-part KL

        alpha_mean = softplus_positive(self.log_alpha_mean)            # Lagrange multiplier for the mean KL (>0)
        alpha_std = softplus_positive(self.log_alpha_std)             # Lagrange multiplier for the covariance KL (>0)

        # KL penalty added to the *policy* objective; alpha is detached so it acts as a fixed weight
        # while theta is updated (the Lagrangian's inner maximization over theta).
        kl_penalty = alpha_mean.detach() * kl_mean + alpha_std.detach() * kl_std
        # Dual ascent on alpha (KL detached): gradient is (eps - KL); minimizing this loss drives
        # alpha UP when KL > eps (tighten) and toward 0 when KL < eps (relax) -> enforces KL ~= eps.
        alpha_loss = (
            alpha_mean * (cfg.epsilon_mean - kl_mean.detach())
            + alpha_std * (cfg.epsilon_std - kl_std.detach())
        )

        # One scalar objective bundles: M-step fit + trust-region penalty + alpha dual + eta dual.
        # The detach pattern means each term's gradient reaches only its own parameters.
        actor_dual_loss = policy_loss + kl_penalty + alpha_loss + temperature_loss

        self.policy_opt.zero_grad(set_to_none=True)                   # clear policy grads
        self.dual_opt.zero_grad(set_to_none=True)                     # clear eta/alpha grads
        actor_dual_loss.backward()                                    # backprop everything at once
        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.grad_clip)  # stabilize the policy step
        self.policy_opt.step()                                        # ascend the weighted-MLE objective (theta)
        self.dual_opt.step()                                          # adjust eta, alpha toward their constraints

        # Keep the raw (pre-softplus) dual params from underflowing / collapsing to 0.
        with torch.no_grad():
            self.log_temperature.clamp_(min=-18.0)
            self.log_alpha_mean.clamp_(min=-18.0)
            self.log_alpha_std.clamp_(min=-18.0)

        # Effective sample size of the per-state weights (1/sum w^2): ~M means q≈uniform (eta large),
        # ~1 means q≈argmax (eta small). A handy gauge that the temperature is in a sane range.
        ess = (1.0 / (weights.pow(2).sum(dim=0) + 1e-12)).mean().item()
        return {
            "policy_loss": policy_loss.item(),
            "kl_mean": kl_mean.item(),
            "kl_std": kl_std.item(),
            "temperature": temperature.item(),
            "alpha_mean": alpha_mean.item(),
            "alpha_std": alpha_std.item(),
            "estep_q_mean": target_q.mean().item(),
            "weights_ess": ess,
            "policy_std_mean": online_std.mean().item(),
        }

    # --- target networks ------------------------------------------------- #
    def maybe_update_targets(self) -> None:
        self.num_updates += 1
        if self.num_updates % self.cfg.target_update_period == 0:
            self.policy_target.load_state_dict(self.policy.state_dict())
        if self.num_updates % (self.cfg.critic_target_update_period or self.cfg.target_update_period) == 0:
            self.critic_target.load_state_dict(self.critic.state_dict())


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
class Logger:
    def __init__(self, cfg: Config):
        self.enabled = cfg.track
        if cfg.track and wandb is None:
            print("[wandb] --track was set but wandb is not installed; logging to stdout only.")
            self.enabled = False
        if self.enabled:
            env_tag = cfg.env_id.replace("/", "-").replace(":", "-")
            if cfg.run_name is None:
                cfg.run_name = f"mpo-{env_tag}-s{cfg.seed}-{int(time.time())}"
            if cfg.wandb_group is None:
                cfg.wandb_group = f"mpo-{env_tag}"
            wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                name=cfg.run_name,
                group=cfg.wandb_group,
                job_type=cfg.wandb_job_type,
                tags=[t for t in cfg.wandb_tags.split(",") if t] or None,
                mode=cfg.wandb_mode,
                config=asdict(cfg),
            )

    def log(self, data: dict, step: int) -> None:
        if self.enabled:
            wandb.log(data, step=step)

    def finish(self) -> None:
        if self.enabled:
            wandb.finish()


# --------------------------------------------------------------------------- #
# Environment / evaluation
# --------------------------------------------------------------------------- #
def make_env(env_id: str, seed: int) -> gym.Env:
    env = gym.make(env_id)
    env.reset(seed=seed)            # seeds the env's RNG; later reset() calls continue from it
    env.action_space.seed(seed)
    return env


def evaluate(agent: MPO, env: gym.Env, episodes: int) -> float:
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        total = 0.0
        while not done:
            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    return float(np.mean(returns))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(cfg: Config) -> None:
    device = get_device(cfg.device)
    set_seed(cfg.seed)
    print(f"[mpo] env={cfg.env_id} device={device} seed={cfg.seed} total_steps={cfg.total_steps:,}")

    env = make_env(cfg.env_id, cfg.seed)
    eval_env = make_env(cfg.env_id, cfg.seed + 12_345)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))

    agent = MPO(obs_dim, act_dim, env.action_space.low, env.action_space.high, cfg, device)
    buffer = ReplayBuffer(cfg.replay_size, obs_dim, act_dim, device)
    logger = Logger(cfg)

    obs, _ = env.reset(seed=cfg.seed)
    ep_keys = ("obs", "actions", "rewards", "next_obs", "beh_logp")
    ep = {k: [] for k in ep_keys}
    ep_return, ep_len = 0.0, 0
    last_metrics: dict = {}
    start_time = time.time()
    log_uniform = float(-np.sum(np.log(agent.action_high_np - agent.action_low_np)))  # warmup behavior log-prob
    L = cfg.retrace_seq_len
    n_windows = max(1, cfg.batch_size // L)

    for step in range(1, cfg.total_steps + 1):
        # ---- collect a transition (into the current episode) ----
        agent.obs_rms.update(np.asarray(obs, dtype=np.float32)[None])  # accumulate obs stats
        if step <= cfg.start_steps:
            action = env.action_space.sample()
            beh_logp = log_uniform
        else:
            action, beh_logp = agent.act_with_logp(obs)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        ep["obs"].append(np.asarray(obs, np.float32))
        ep["actions"].append(np.asarray(action, np.float32))
        ep["rewards"].append(np.float32(reward))
        ep["next_obs"].append(np.asarray(next_obs, np.float32))
        ep["beh_logp"].append(np.float32(beh_logp))
        obs = next_obs
        ep_return += reward
        ep_len += 1

        if terminated or truncated:
            # store the whole episode; bootstrap only on genuine termination.
            buffer.add_episode(np.asarray(ep["obs"], np.float32), np.asarray(ep["actions"], np.float32),
                               np.asarray(ep["rewards"], np.float32), np.asarray(ep["next_obs"], np.float32),
                               np.asarray(ep["beh_logp"], np.float32), terminated)
            logger.log({"train/episodic_return": ep_return, "train/episodic_length": ep_len}, step)
            print(f"step={step:>8} train_return={ep_return:8.1f} len={ep_len}")
            obs, _ = env.reset()
            ep = {k: [] for k in ep_keys}
            ep_return, ep_len = 0.0, 0

        # ---- learn ----
        if step > cfg.start_steps and buffer.size >= cfg.batch_size:
            for _ in range(cfg.updates_per_step):
                windows = buffer.sample_windows(n_windows, L)
                states = buffer.sample_states(cfg.batch_size)
                if windows is None or states is None:
                    continue
                critic_metrics = agent.update_critic(windows)
                actor_metrics = agent.update_actor(states)
                agent.maybe_update_targets()
                last_metrics = {**critic_metrics, **actor_metrics}

            if step % cfg.log_interval == 0 and last_metrics:
                sps = int(step / (time.time() - start_time))
                logger.log(
                    {**{f"train/{k}": v for k, v in last_metrics.items()}, "train/sps": sps},
                    step,
                )
                print(
                    f"step={step:>8} sps={sps:>5} "
                    f"q={last_metrics['q_mean']:8.2f} "
                    f"critic_loss={last_metrics['critic_loss']:8.3f} "
                    f"kl_mean={last_metrics['kl_mean']:.4f} kl_std={last_metrics['kl_std']:.6f} "
                    f"eta={last_metrics['temperature']:.3f} "
                    f"a_mu={last_metrics['alpha_mean']:.2f} a_sig={last_metrics['alpha_std']:.2f}"
                )

        # ---- evaluate ----
        if step % cfg.eval_interval == 0:
            eval_return = evaluate(agent, eval_env, cfg.eval_episodes)
            logger.log({"eval/episodic_return": eval_return}, step)
            print(f"step={step:>8} === eval_return={eval_return:8.1f} (over {cfg.eval_episodes} eps) ===")

    if cfg.save_path:
        torch.save(
            {
                "policy": agent.policy.state_dict(),
                "critic": agent.critic.state_dict(),
                "obs_rms": agent.obs_rms.state_dict(),
                "config": asdict(cfg),
            },
            cfg.save_path,
        )
        print(f"[mpo] saved checkpoint to {cfg.save_path}")

    logger.finish()
    env.close()
    eval_env.close()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> Config:
    d = Config()
    p = argparse.ArgumentParser(description="Single-file MPO for continuous control.")
    p.add_argument("--env-id", default=d.env_id)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device, choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--total-steps", type=int, default=d.total_steps)
    p.add_argument("--start-steps", type=int, default=d.start_steps)
    p.add_argument("--updates-per-step", type=int, default=d.updates_per_step)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--replay-size", type=int, default=d.replay_size)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--action-samples", type=int, default=d.action_samples)
    p.add_argument("--dual-epsilon", type=float, default=d.dual_epsilon)
    p.add_argument("--fixed-temperature", type=float, default=d.fixed_temperature,
                   help="> 0: hold eta fixed at this value (no temperature dual)")
    p.add_argument("--adv-norm", default=d.adv_norm, choices=["none", "group"],
                   help="group: z-score Q over each state's sampled actions before the E-step")
    p.add_argument("--top-k-fraction", type=float, default=d.top_k_fraction,
                   help="keep each state's top fraction of the sampled actions in the E-step")
    p.add_argument("--epsilon-mean", type=float, default=d.epsilon_mean)
    p.add_argument("--epsilon-std", type=float, default=d.epsilon_std)
    p.add_argument("--critic-next-samples", type=int, default=d.critic_next_samples)
    p.add_argument("--retrace-seq-len", type=int, default=d.retrace_seq_len,
                   help="Retrace sequence length (1 = 1-step expected-SARSA TD)")
    p.add_argument("--retrace-lambda", type=float, default=d.retrace_lambda)
    p.add_argument("--policy-lr", type=float, default=d.policy_lr)
    p.add_argument("--critic-lr", type=float, default=d.critic_lr)
    p.add_argument("--dual-lr", type=float, default=d.dual_lr)
    p.add_argument("--target-update-period", type=int, default=d.target_update_period)
    p.add_argument("--critic-target-update-period", type=int, default=d.critic_target_update_period,
                   help="> 0: sync the critic target on its own period (default: --target-update-period)")
    p.add_argument("--policy-adam-beta1", type=float, default=d.policy_adam_beta1)
    p.add_argument("--grad-clip", type=float, default=d.grad_clip)
    p.add_argument("--no-obs-norm", dest="obs_norm", action="store_false",
                   help="disable running observation normalization (paper-faithful raw obs)")
    p.set_defaults(obs_norm=d.obs_norm)
    p.add_argument("--obs-clip", type=float, default=d.obs_clip)
    p.add_argument("--init-std", type=float, default=d.init_std)
    p.add_argument("--eval-interval", type=int, default=d.eval_interval)
    p.add_argument("--eval-episodes", type=int, default=d.eval_episodes)
    p.add_argument("--log-interval", type=int, default=d.log_interval)
    p.add_argument("--track", action="store_true")
    p.add_argument("--wandb-project", default=d.wandb_project)
    p.add_argument("--wandb-entity", default=d.wandb_entity)
    p.add_argument("--wandb-mode", default=d.wandb_mode, choices=["online", "offline", "disabled"])
    p.add_argument("--run-name", default=d.run_name)
    p.add_argument("--wandb-group", default=d.wandb_group)
    p.add_argument("--wandb-job-type", default=d.wandb_job_type)
    p.add_argument("--wandb-tags", default=d.wandb_tags, help="comma-separated")
    p.add_argument("--policy-hidden", default=",".join(map(str, d.policy_hidden)),
                   help="comma-separated hidden sizes, e.g. 256,256,256")
    p.add_argument("--critic-hidden", default=",".join(map(str, d.critic_hidden)),
                   help="comma-separated hidden sizes, e.g. 512,512,256")
    p.add_argument("--save-path", default=d.save_path)
    args = vars(p.parse_args())

    args["policy_hidden"] = tuple(int(x) for x in args["policy_hidden"].split(","))
    args["critic_hidden"] = tuple(int(x) for x in args["critic_hidden"].split(","))
    return Config(**{k: v for k, v in args.items() if k in Config.__dataclass_fields__})


if __name__ == "__main__":
    train(parse_args())
