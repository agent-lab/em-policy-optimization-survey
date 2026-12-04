"""
V-MPO: On-Policy Maximum a Posteriori Policy Optimization
=========================================================
Single-file PyTorch implementation of V-MPO for discrete AND continuous control:

  Song, Abdolmaleki, Springenberg, et al. 2019,
  "V-MPO: On-Policy Maximum a Posteriori Policy Optimization for Discrete and
   Continuous Control"  (arXiv:1909.12238)

V-MPO is the on-policy, *state-value* sibling of MPO. Instead of a Q-critic and
re-sampled actions, it uses a value function V(s), forms advantages from returns,
and runs the same EM-style policy improvement:

  Value / advantage:
      A_t = GAE(gamma, lambda) advantage,  G_t = A_t + V(s_t)
      L_V(phi) = 1/2 * mean_t ( V_phi(s_t) - G_t )^2                       (Eq. 6)

  E-step -- non-parametric weights over the TOP-HALF advantages D~ of the batch (sec. 4.2.1):
      psi(s,a) = exp(A(s,a)/eta) / sum_{D~} exp(A/eta)
      L_pi(theta) = - sum_{D~} psi(s,a) log pi_theta(a|s)                  (Eq. 3)
      L_eta(eta)  = eta*eps_eta + eta*log( (1/|D~|) sum_{D~} exp(A/eta) )  (Eq. 4)
   The SAME top-50% subset feeds psi and the temperature dual.

  M-step -- KL trust region KL(pi_old || pi_theta) over the FULL batch D (Eqs. 5, 24-27):
      discrete:   L_alpha = alpha*(eps_alpha - sg[KL]) ;  policy pays sg[alpha]*KL
      continuous: decoupled into mean / covariance parts with alpha_mu, alpha_sigma
                  KL_mu = 1/2 (mu-mu_old)^T Sigma_old^-1 (mu-mu_old)        (Eq. 25)
                  KL_S  = 1/2 [ tr(Sigma^-1 Sigma_old) - d + ln|Sigma|/|Sigma_old| ] (Eq. 26)
   The policy likelihood itself is NOT decoupled (unlike MPO).

  pi_old is a TARGET policy: it collects the data, anchors the KL, and is hard-synced
  from the online policy every `target_update_period` updates (paper sec. 4).

The training recipe (the defaults below): 8 parallel envs x 1024 steps per batch, ONE
plain-SGD step on eta per batch (E-step on the full batch), 8 full-batch M-step passes each
with a plain-SGD alpha step, tanh MLPs with orthogonal init, per-group gradient clipping
(policy / log-std / value), reward normalization + clipping, running obs normalization,
linear LR annealing, no PopArt.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal, kl_divergence

import gymnasium as gym

try:
    import wandb
except ImportError:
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

    # on-policy collection / optimization
    num_envs: int = 8                  # parallel environments (stepped synchronously)
    rollout_steps: int = 1024          # steps per env per batch -> batch = num_envs * rollout_steps
    m_steps: int = 8                   # full-batch M-step gradient passes per batch
    target_update_period: int = 5      # hard-sync pi_old <- pi_theta every N batches
    gamma: float = 0.98
    gae_lambda: float = 0.92

    # learning rates (Adam for the networks, plain SGD for the duals)
    policy_lr: float = 2e-4
    value_lr: float = 3e-4
    adam_eps: float = 1e-5
    anneal_lr: bool = True             # linear decay of the network lrs to 0 over training

    # E-step
    eps_eta: float = 0.05              # temperature KL bound
    top_k_fraction: float = 0.5        # keep top 50% of advantages (D~)
    adv_norm: str = "none"             # none | batch: z-score advantages over the batch (DAR-style; V(s) is the baseline)
    init_eta: float = 1.0
    eta_lr: float = 0.02               # one SGD step on eta per batch (0 holds eta fixed at init_eta)
    eta_solve: str = "sgd"             # sgd: that one step | exact: set eta to the dual's minimizer each batch

    # M-step trust region (discrete uses eps_alpha; continuous uses eps_mu / eps_sigma)
    eps_alpha: float = 0.01            # categorical KL bound
    eps_mu: float = 0.05               # Gaussian mean KL bound
    eps_sigma: float = 5e-3            # Gaussian covariance KL bound (deliberately << eps_mu)
    init_alpha: float = 1.0            # warm start for every alpha
    alpha_lr: float = 0.01             # one SGD step on the alphas per M-step pass
    alpha_min: float = 0.01
    alpha_max: float = 10.0

    # optimization details
    grad_clip_policy: float = 5.0      # policy torso + mean/logits head
    grad_clip_logstd: float = 2.0      # log-std head (clipped separately so it is not starved)
    grad_clip_value: float = 1.0       # value torso + head
    obs_norm: bool = True              # running observation normalization
    obs_clip: float = 10.0             # clip normalized observations to +/- this
    reward_norm: bool = True           # scale rewards by the running std of the discounted return
    reward_norm_gamma: float = 0.99    # discount of that return tracker (NormalizeReward's default)
    reward_clip: float = 10.0          # clip normalized rewards to +/- this

    # network architecture (separate policy / value torsos)
    hidden: Tuple[int, ...] = (512, 256)
    log_std_min: float = -3.0
    log_std_max: float = 1.0

    # evaluation
    eval_interval: int = 25_000        # env steps between evals
    eval_episodes: int = 5

    # logging
    track: bool = False
    wandb_project: str = "vmpo"
    wandb_entity: Optional[str] = None
    wandb_mode: str = "online"
    run_name: Optional[str] = None     # default: vmpo-<env>-s<seed>-<timestamp>
    wandb_group: Optional[str] = None  # default: vmpo-<env> (groups seeds/runs together)
    wandb_job_type: Optional[str] = None
    wandb_tags: str = ""               # comma-separated

    save_path: str = ""


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(name)


@torch.no_grad()
def solve_eta(adv: torch.Tensor, eps: float, iters: int = 60) -> float:
    """Exact minimizer of the temperature dual eta*eps + eta*log mean exp(A/eta) over the kept
    advantages: the eta at which psi = softmax(A/eta) sits exactly eps nats from uniform.
    KL(psi || uniform) falls monotonically as eta grows, so bisection on log(eta) finds it."""
    a = (adv - adv.max()).double()
    log_n = math.log(a.numel())

    def kl_from_uniform(log_eta: float) -> float:
        log_psi = torch.log_softmax(a / math.exp(log_eta), 0)
        return float((log_psi.exp() * log_psi).sum()) + log_n

    lo, hi = math.log(1e-6), math.log(1e6)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if kl_from_uniform(mid) > eps:
            lo = mid                                     # target too sharp: raise eta
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


def make_torso(in_dim: int, hidden: Tuple[int, ...]) -> Tuple[nn.Sequential, int]:
    """Tanh MLP with orthogonal init (tanh beat ELU/ReLU for V-MPO on MuJoCo)."""
    layers, last = [], in_dim
    for h in hidden:
        layers += [layer_init(nn.Linear(last, h)), nn.Tanh()]
        last = h
    return nn.Sequential(*layers), last


class RunningMeanStd(nn.Module):
    """Welford running mean/var kept as buffers (so it travels with state_dict and is
    copied into the target policy on every sync). Identity when disabled."""

    def __init__(self, dim: int, clip: float, enabled: bool):
        super().__init__()
        self.enabled, self.clip = enabled, clip
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if not self.enabled:
            return
        batch_mean, batch_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        self.var.copy_((self.var * self.count + batch_var * n + delta.pow(2) * self.count * n / total) / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


class RewardScaler:
    """Divides each reward by the running std of the discounted return, then clips
    (the standard `NormalizeReward` + clip wrapper pair, one return tracker per env)."""

    def __init__(self, num_envs: int, gamma: float, clip: float, enabled: bool):
        self.enabled, self.gamma, self.clip = enabled, gamma, clip
        self.ret = np.zeros(num_envs, np.float64)
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, rewards: np.ndarray, terminated: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return rewards.astype(np.float32)
        self.ret = self.ret * self.gamma * (1.0 - terminated) + rewards
        batch_mean, batch_var, n = self.ret.mean(), self.ret.var(), len(self.ret)
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + batch_var * n + delta ** 2 * self.count * n / total) / total
        self.count = total
        return np.clip(rewards / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    """Separate policy and value torsos behind a shared obs normalizer. The policy is a
    diagonal Gaussian with a linear mean and state-dependent clamped log-std (no tanh
    squashing; actions are clipped at the env) or a categorical over discrete actions."""

    def __init__(self, obs_dim: int, act_dim: int, discrete: bool, cfg: Config):
        super().__init__()
        self.discrete = discrete
        self.obs_rms = RunningMeanStd(obs_dim, cfg.obs_clip, cfg.obs_norm)
        self.pi_torso, last = make_torso(obs_dim, cfg.hidden)
        self.v_torso, v_last = make_torso(obs_dim, cfg.hidden)
        self.v_head = layer_init(nn.Linear(v_last, 1), std=1.0)
        if discrete:
            self.logits_head = layer_init(nn.Linear(last, act_dim), std=0.01)
        else:
            self.mean_head = layer_init(nn.Linear(last, act_dim), std=0.01)
            self.log_std_head = layer_init(nn.Linear(last, act_dim), std=0.01)  # std starts at ~1
            self.log_std_min, self.log_std_max = cfg.log_std_min, cfg.log_std_max

    def policy(self, obs: torch.Tensor):
        """Discrete: logits. Continuous: (mean, log_std)."""
        h = self.pi_torso(self.obs_rms(obs))
        if self.discrete:
            return self.logits_head(h)
        return self.mean_head(h), self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_head(self.v_torso(self.obs_rms(obs))).squeeze(-1)

    def param_groups(self):
        """(policy, log_std, value) parameter lists -- each is gradient-clipped on its own."""
        head = [self.logits_head] if self.discrete else [self.mean_head]
        policy = list(self.pi_torso.parameters()) + [p for m in head for p in m.parameters()]
        log_std = [] if self.discrete else list(self.log_std_head.parameters())
        value = list(self.v_torso.parameters()) + list(self.v_head.parameters())
        return policy, log_std, value


# --------------------------------------------------------------------------- #
# Rollout buffer (on-policy, time-major over num_envs parallel envs)
# --------------------------------------------------------------------------- #
class RolloutBuffer:
    def __init__(self, T: int, N: int, obs_dim: int, act_dim: int, discrete: bool):
        self.T, self.N, self.discrete = T, N, discrete
        self.obs = np.zeros((T, N, obs_dim), np.float32)
        self.rewards = np.zeros((T, N), np.float32)
        self.dones = np.zeros((T, N), np.float32)
        self.values = np.zeros((T, N), np.float32)
        if discrete:
            self.actions = np.zeros((T, N), np.int64)
            self.old_logits = np.zeros((T, N, act_dim), np.float32)
        else:
            self.actions = np.zeros((T, N, act_dim), np.float32)
            self.old_mean = np.zeros((T, N, act_dim), np.float32)
            self.old_log_std = np.zeros((T, N, act_dim), np.float32)

    def compute_returns(self, last_value: np.ndarray, gamma: float, lam: float):
        """GAE(gamma, lam) per env: A_t = sum_l (gamma*lam)^l delta_{t+l}; target G = A + V.
        Episode ends (terminated OR truncated) cut the recursion; a truncated step already
        carries gamma*V(s_final) in its reward, so its delta is correct."""
        adv = np.zeros((self.T, self.N), np.float32)
        last_gae = np.zeros(self.N, np.float32)
        for t in reversed(range(self.T)):
            next_value = last_value if t == self.T - 1 else self.values[t + 1]
            nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * nonterminal * next_value - self.values[t]
            last_gae = delta + gamma * lam * nonterminal * last_gae
            adv[t] = last_gae
        return adv + self.values, adv


# --------------------------------------------------------------------------- #
# V-MPO agent
# --------------------------------------------------------------------------- #
class VMPO:
    def __init__(self, obs_dim, act_dim, discrete, action_low, action_high, cfg: Config, device):
        self.cfg = cfg
        self.device = device
        self.discrete = discrete
        if not discrete:
            self.action_low = np.asarray(action_low, np.float32)
            self.action_high = np.asarray(action_high, np.float32)

        self.net = ActorCritic(obs_dim, act_dim, discrete, cfg).to(device)
        self.target = copy.deepcopy(self.net)                   # pi_old: acts, anchors the KL
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.groups = self.net.param_groups()
        policy_params, log_std_params, value_params = self.groups
        self.optimizer = torch.optim.Adam(
            [{"params": policy_params + log_std_params, "lr": cfg.policy_lr},
             {"params": value_params, "lr": cfg.value_lr}], eps=cfg.adam_eps)

        # Dual variables: raw positive scalars, plain SGD (Adam's momentum makes the
        # multipliers drift when the constraint gradient flips sign), then projected.
        self.eta = nn.Parameter(torch.tensor(float(cfg.init_eta), device=device))
        self.eta_opt = torch.optim.SGD([self.eta], lr=cfg.eta_lr)
        if discrete:
            self.alpha = nn.Parameter(torch.tensor(float(cfg.init_alpha), device=device))
            self.alphas = [self.alpha]
        else:
            self.alpha_mu = nn.Parameter(torch.tensor(float(cfg.init_alpha), device=device))
            self.alpha_sigma = nn.Parameter(torch.tensor(float(cfg.init_alpha), device=device))
            self.alphas = [self.alpha_mu, self.alpha_sigma]
        self.alpha_opt = torch.optim.SGD(self.alphas, lr=cfg.alpha_lr)
        self.num_updates = 0

    # --- acting ---------------------------------------------------------- #
    @torch.no_grad()
    def act(self, obs: np.ndarray):
        """Sample from the TARGET policy for a batch of obs (N, obs_dim). Returns
        (env_actions, stored_actions, old_params, values); values come from the online critic."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        values = self.net.value(obs_t).cpu().numpy()
        if self.discrete:
            logits = self.target.policy(obs_t)
            actions = Categorical(logits=logits).sample().cpu().numpy()
            return actions, actions, (logits.cpu().numpy(), None), values
        mean, log_std = self.target.policy(obs_t)
        raw = Normal(mean, log_std.exp()).sample().cpu().numpy()
        env_actions = np.clip(raw, self.action_low, self.action_high)
        return env_actions, raw, (mean.cpu().numpy(), log_std.cpu().numpy()), values

    @torch.no_grad()
    def act_deterministic(self, obs: np.ndarray):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.discrete:
            return int(self.net.policy(obs_t).argmax(-1).item())
        mean, _ = self.net.policy(obs_t)
        return np.clip(mean.squeeze(0).cpu().numpy(), self.action_low, self.action_high)

    @torch.no_grad()
    def value_of(self, obs: np.ndarray) -> np.ndarray:
        return self.net.value(torch.as_tensor(obs, dtype=torch.float32, device=self.device)).cpu().numpy()

    # --- update (E-step + M-step) ---------------------------------------- #
    def update(self, buf: RolloutBuffer, returns: np.ndarray, advantages: np.ndarray, global_step: int) -> dict:
        cfg = self.cfg
        dev = self.device
        to_t = lambda x, dt=torch.float32: torch.as_tensor(x.reshape(buf.T * buf.N, *x.shape[2:]), dtype=dt, device=dev)

        obs = to_t(buf.obs)                                  # whole batch, flattened over (time, env)
        returns_t = to_t(returns)                            # value targets G_t
        adv_t = to_t(advantages)                             # RAW advantages: eta adapts to their scale
        if cfg.adv_norm == "batch":                          # ...unless z-scored, so a fixed eta tilts consistently
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        if self.discrete:                                   # pi_old, recorded by the target at collection
            actions = to_t(buf.actions, torch.long)
            old_logits = to_t(buf.old_logits)
        else:
            actions = to_t(buf.actions)
            old_mean = to_t(buf.old_mean)
            old_log_std = to_t(buf.old_log_std)

        if cfg.anneal_lr:                                    # linear decay to 0 over training
            frac = max(0.0, 1.0 - global_step / cfg.total_steps)
            self.optimizer.param_groups[0]["lr"] = cfg.policy_lr * frac
            self.optimizer.param_groups[1]["lr"] = cfg.value_lr * frac

        # Fold this batch into the obs statistics once, then keep them frozen for all
        # M-step passes; mirror them into the target so acting sees the same transform.
        self.net.obs_rms.update(obs)
        self.target.obs_rms.load_state_dict(self.net.obs_rms.state_dict())

        # ===================== E-step (non-parametric policy, full batch) =====================
        # psi(s,a) ∝ exp(A/eta) over the TOP-HALF advantages of the whole batch (sec. 4.2.1);
        # the bottom half gets zero weight (it still trains V).
        if cfg.eta_solve == "exact":                         # eta = this batch's dual minimizer
            with torch.no_grad():
                k = max(1, int(cfg.top_k_fraction * adv_t.numel()))
                kept = adv_t[adv_t >= torch.topk(adv_t, k).values.min()]
                self.eta.fill_(solve_eta(kept, cfg.eps_eta))
        scaled = adv_t / self.eta                            # A/eta; eta is live here
        max_scaled = scaled.max().detach()                   # shift for numerical stability
        with torch.no_grad():
            k = max(1, int(cfg.top_k_fraction * scaled.numel()))
            threshold = torch.topk(scaled.detach(), k).values.min()
            mask = (scaled.detach() >= threshold).float()    # top-k selection (ties kept)
        unnorm = mask * torch.exp(scaled - max_scaled)
        sum_w, n_sel = unnorm.sum() + 1e-8, mask.sum()
        psi = (unnorm / sum_w).detach()                      # fixed M-step target (pre-step eta)
        # Temperature dual L_eta = eta*(eps_eta + log mean_{D~} exp(A/eta)) (Eq. 4): one SGD step.
        loss_eta = self.eta * (cfg.eps_eta + torch.log(sum_w) + max_scaled - torch.log(n_sel))
        if cfg.eta_solve == "sgd":
            self.eta_opt.zero_grad(set_to_none=True)
            loss_eta.backward()
            self.eta_opt.step()
            with torch.no_grad():
                self.eta.clamp_(min=1e-8)
        kept_psi = psi[mask > 0]
        estep_kl = (kept_psi * kept_psi.clamp_min(1e-30).log()).sum() + torch.log(n_sel)   # KL(psi || uniform)

        # ===================== M-step (fit parametric policy), m_steps full-batch passes =====================
        policy_params, log_std_params, value_params = self.groups
        for _ in range(cfg.m_steps):
            v_pred = self.net.value(obs)
            if self.discrete:
                new_logits = self.net.policy(obs)
                new_dist = Categorical(logits=new_logits)
                logp = new_dist.log_prob(actions)
                kl = kl_divergence(Categorical(logits=old_logits), new_dist).mean()   # KL(old||new), full batch
                kls, eps = [kl], [cfg.eps_alpha]
            else:
                new_mean, new_log_std = self.net.policy(obs)
                logp = Normal(new_mean, new_log_std.exp()).log_prob(actions).sum(-1)
                old_var, new_var = (2 * old_log_std).exp(), (2 * new_log_std).exp()
                # Decoupled Gaussian KL(old||new) over the full batch: mean part with the old covariance
                # (Eq. 25), covariance part with the old mean (Eq. 26), summed over action dims.
                kl_mu = (0.5 * (new_mean - old_mean).pow(2) / old_var).sum(-1).mean()
                kl_sigma = (0.5 * (old_var / new_var - 1.0 + 2.0 * (new_log_std - old_log_std))).sum(-1).mean()
                kls, eps = [kl_mu, kl_sigma], [cfg.eps_mu, cfg.eps_sigma]

            # (a) cross-entropy E_psi[-log pi_theta] over the selected half (Eq. 3).
            loss_pi = -(psi * logp).sum()

            # (b) dual ascent on each alpha: alpha*(eps - sg[KL]); one SGD step, then project.
            loss_alpha = sum(a * (e - kl_.detach()) for a, e, kl_ in zip(self.alphas, eps, kls))
            self.alpha_opt.zero_grad(set_to_none=True)
            loss_alpha.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                for a in self.alphas:
                    a.clamp_(cfg.alpha_min, cfg.alpha_max)

            # (c) policy pays sg[alpha]*KL; value regression rides along in the same Adam step.
            kl_penalty = sum(a.detach() * kl_ for a, kl_ in zip(self.alphas, kls))
            loss_value = 0.5 * F.mse_loss(v_pred, returns_t)
            loss = loss_pi + kl_penalty + loss_value
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy_params, cfg.grad_clip_policy)
            if log_std_params:
                nn.utils.clip_grad_norm_(log_std_params, cfg.grad_clip_logstd)
            nn.utils.clip_grad_norm_(value_params, cfg.grad_clip_value)
            self.optimizer.step()

        # pi_old jumps forward every target_update_period batches (paper's T_target).
        self.num_updates += 1
        if self.num_updates % cfg.target_update_period == 0:
            self.target.load_state_dict(self.net.state_dict())

        metrics = {
            "loss_pi": loss_pi.item(), "loss_eta": loss_eta.item(),
            "loss_alpha": loss_alpha.item(), "loss_value": loss_value.item(),
            "eta": self.eta.item(), "estep_kl": estep_kl.item(),
            "psi_ess": (1.0 / (psi.pow(2).sum() + 1e-12)).item(),
            "adv_mean": float(advantages.mean()), "adv_std": float(advantages.std()),   # raw, pre-z-score
            "return_mean": returns_t.mean().item(),
            "explained_var": (1.0 - (returns_t - v_pred.detach()).var() / (returns_t.var() + 1e-8)).item(),
            "policy_lr": self.optimizer.param_groups[0]["lr"],
        }
        if self.discrete:
            metrics.update(kl=kl.item(), alpha=self.alpha.item())
        else:
            metrics.update(kl_mu=kl_mu.item(), kl_sigma=kl_sigma.item(),
                           alpha_mu=self.alpha_mu.item(), alpha_sigma=self.alpha_sigma.item(),
                           policy_std_mean=new_log_std.exp().mean().item())
        return metrics


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
class Logger:
    def __init__(self, cfg: Config):
        self.enabled = cfg.track
        if cfg.track and wandb is None:
            print("[wandb] --track set but wandb not installed; stdout only.")
            self.enabled = False
        if self.enabled:
            env_tag = cfg.env_id.replace("/", "-").replace(":", "-")
            if cfg.run_name is None:
                cfg.run_name = f"vmpo-{env_tag}-s{cfg.seed}-{int(time.time())}"
            if cfg.wandb_group is None:
                cfg.wandb_group = f"vmpo-{env_tag}"
            wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity,
                       name=cfg.run_name, group=cfg.wandb_group, job_type=cfg.wandb_job_type,
                       tags=[t for t in cfg.wandb_tags.split(",") if t] or None,
                       mode=cfg.wandb_mode, config=asdict(cfg))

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
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def evaluate(agent: VMPO, env: gym.Env, episodes: int) -> float:
    """Deterministic online policy on an un-normalized env (raw returns)."""
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done, total = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(agent.act_deterministic(obs))
            total += r
            done = term or trunc
        returns.append(total)
    return float(np.mean(returns))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(cfg: Config) -> None:
    device = get_device(cfg.device)
    set_seed(cfg.seed)
    N, T = cfg.num_envs, cfg.rollout_steps
    envs = [make_env(cfg.env_id, cfg.seed + i) for i in range(N)]
    eval_env = make_env(cfg.env_id, cfg.seed + 12_345)

    space = envs[0].action_space
    obs_dim = int(np.prod(envs[0].observation_space.shape))
    discrete = isinstance(space, gym.spaces.Discrete)
    if discrete:
        act_dim, low, high = int(space.n), None, None
    else:
        act_dim, low, high = int(np.prod(space.shape)), space.low, space.high
    print(f"[vmpo] env={cfg.env_id} device={device} discrete={discrete} obs_dim={obs_dim} "
          f"act_dim={act_dim} batch={N}x{T} total_steps={cfg.total_steps:,}")

    agent = VMPO(obs_dim, act_dim, discrete, low, high, cfg, device)
    buf = RolloutBuffer(T, N, obs_dim, act_dim, discrete)
    scaler = RewardScaler(N, cfg.reward_norm_gamma, cfg.reward_clip, cfg.reward_norm)
    logger = Logger(cfg)

    obs = np.stack([env.reset(seed=cfg.seed + i)[0] for i, env in enumerate(envs)]).astype(np.float32)
    ep_return, ep_len = np.zeros(N), np.zeros(N, np.int64)
    global_step = 0
    next_eval = cfg.eval_interval
    start_time = time.time()

    while global_step < cfg.total_steps:
        # ---------------- collect a rollout with the target policy ----------------
        for t in range(T):
            env_actions, store_actions, old_params, values = agent.act(obs)
            next_obs = np.empty_like(obs)
            rewards, terminated, truncated = np.zeros(N), np.zeros(N), np.zeros(N)
            final_obs = {}
            for i, env in enumerate(envs):
                o, r, term, trunc, _ = env.step(env_actions[i])
                rewards[i], terminated[i], truncated[i] = r, term, trunc
                ep_return[i] += r
                ep_len[i] += 1
                if term or trunc:
                    if trunc and not term:
                        final_obs[i] = o
                    logger.log({"train/episodic_return": ep_return[i], "train/episodic_length": ep_len[i]},
                               global_step + i + 1)
                    ep_return[i], ep_len[i] = 0.0, 0
                    o, _ = env.reset()
                next_obs[i] = o
            global_step += N

            stored = scaler(rewards, terminated)
            if final_obs:
                # bootstrap truncated tails so the time limit isn't treated as terminal
                idx = list(final_obs)
                stored[idx] += cfg.gamma * agent.value_of(np.stack([final_obs[i] for i in idx]))
            buf.obs[t], buf.actions[t], buf.rewards[t], buf.values[t] = obs, store_actions, stored, values
            buf.dones[t] = np.maximum(terminated, truncated)
            if discrete:
                buf.old_logits[t] = old_params[0]
            else:
                buf.old_mean[t], buf.old_log_std[t] = old_params
            obs = next_obs.astype(np.float32)

        # ---------------- returns / advantages ----------------
        returns, advantages = buf.compute_returns(agent.value_of(obs), cfg.gamma, cfg.gae_lambda)

        # ---------------- V-MPO update ----------------
        metrics = agent.update(buf, returns, advantages, global_step)

        sps = int(global_step / (time.time() - start_time))
        logger.log({**{f"train/{k}": v for k, v in metrics.items()}, "train/sps": sps}, global_step)
        if discrete:
            print(f"step={global_step:>8} sps={sps:>5} V_loss={metrics['loss_value']:7.3f} "
                  f"ev={metrics['explained_var']:5.2f} kl={metrics['kl']:.4f} eta={metrics['eta']:.3f} kl_q={metrics['estep_kl']:.4f} "
                  f"alpha={metrics['alpha']:.3f} ess={metrics['psi_ess']:.0f}")
        else:
            print(f"step={global_step:>8} sps={sps:>5} V_loss={metrics['loss_value']:7.3f} "
                  f"ev={metrics['explained_var']:5.2f} kl_mu={metrics['kl_mu']:.4f} "
                  f"kl_sig={metrics['kl_sigma']:.5f} eta={metrics['eta']:.3f} kl_q={metrics['estep_kl']:.4f} "
                  f"a_mu={metrics['alpha_mu']:.3f} a_sig={metrics['alpha_sigma']:.3f} "
                  f"std={metrics['policy_std_mean']:.3f}")

        # ---------------- evaluation ----------------
        if global_step >= next_eval:
            eval_ret = evaluate(agent, eval_env, cfg.eval_episodes)
            logger.log({"eval/episodic_return": eval_ret}, global_step)
            print(f"step={global_step:>8} === eval_return={eval_ret:8.1f} (over {cfg.eval_episodes} eps) ===")
            while next_eval <= global_step:
                next_eval += cfg.eval_interval

    if cfg.save_path:
        torch.save({"net": agent.net.state_dict(), "config": asdict(cfg)}, cfg.save_path)
        print(f"[vmpo] saved checkpoint to {cfg.save_path}")

    logger.finish()
    for env in envs:
        env.close()
    eval_env.close()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> Config:
    d = Config()
    p = argparse.ArgumentParser(description="Single-file V-MPO (discrete + continuous).")
    p.add_argument("--env-id", default=d.env_id)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device, choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--total-steps", type=int, default=d.total_steps)
    p.add_argument("--num-envs", type=int, default=d.num_envs)
    p.add_argument("--rollout-steps", type=int, default=d.rollout_steps, help="steps per env per batch")
    p.add_argument("--m-steps", type=int, default=d.m_steps)
    p.add_argument("--target-update-period", type=int, default=d.target_update_period)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--gae-lambda", type=float, default=d.gae_lambda)
    p.add_argument("--policy-lr", type=float, default=d.policy_lr)
    p.add_argument("--value-lr", type=float, default=d.value_lr)
    p.add_argument("--no-anneal-lr", dest="anneal_lr", action="store_false")
    p.add_argument("--eps-eta", type=float, default=d.eps_eta)
    p.add_argument("--top-k-fraction", type=float, default=d.top_k_fraction)
    p.add_argument("--adv-norm", default=d.adv_norm, choices=["none", "batch"],
                   help="batch: z-score advantages over the batch before the E-step")
    p.add_argument("--init-eta", type=float, default=d.init_eta)
    p.add_argument("--eta-lr", type=float, default=d.eta_lr, help="0 holds eta fixed at --init-eta")
    p.add_argument("--eta-solve", default=d.eta_solve, choices=["sgd", "exact"],
                   help="exact: set eta to the temperature dual's minimizer on every batch")
    p.add_argument("--eps-alpha", type=float, default=d.eps_alpha)
    p.add_argument("--eps-mu", type=float, default=d.eps_mu)
    p.add_argument("--eps-sigma", type=float, default=d.eps_sigma)
    p.add_argument("--init-alpha", type=float, default=d.init_alpha)
    p.add_argument("--alpha-lr", type=float, default=d.alpha_lr)
    p.add_argument("--alpha-max", type=float, default=d.alpha_max)
    p.add_argument("--grad-clip-policy", type=float, default=d.grad_clip_policy)
    p.add_argument("--grad-clip-logstd", type=float, default=d.grad_clip_logstd)
    p.add_argument("--grad-clip-value", type=float, default=d.grad_clip_value)
    p.add_argument("--no-obs-norm", dest="obs_norm", action="store_false",
                   help="disable running observation normalization")
    p.add_argument("--obs-clip", type=float, default=d.obs_clip)
    p.add_argument("--no-reward-norm", dest="reward_norm", action="store_false",
                   help="disable reward normalization (e.g. for rewards already bounded in [0, 1])")
    p.add_argument("--reward-norm-gamma", type=float, default=d.reward_norm_gamma)
    p.add_argument("--reward-clip", type=float, default=d.reward_clip)
    p.set_defaults(obs_norm=d.obs_norm, reward_norm=d.reward_norm, anneal_lr=d.anneal_lr)
    p.add_argument("--log-std-min", type=float, default=d.log_std_min)
    p.add_argument("--log-std-max", type=float, default=d.log_std_max)
    p.add_argument("--eval-interval", type=int, default=d.eval_interval)
    p.add_argument("--eval-episodes", type=int, default=d.eval_episodes)
    p.add_argument("--track", action="store_true")
    p.add_argument("--wandb-project", default=d.wandb_project)
    p.add_argument("--wandb-entity", default=d.wandb_entity)
    p.add_argument("--wandb-mode", default=d.wandb_mode, choices=["online", "offline", "disabled"])
    p.add_argument("--run-name", default=d.run_name)
    p.add_argument("--wandb-group", default=d.wandb_group)
    p.add_argument("--wandb-job-type", default=d.wandb_job_type)
    p.add_argument("--wandb-tags", default=d.wandb_tags, help="comma-separated")
    p.add_argument("--hidden", default=",".join(map(str, d.hidden)), help="comma-separated, e.g. 512,256")
    p.add_argument("--save-path", default=d.save_path)
    args = vars(p.parse_args())
    args["hidden"] = tuple(int(x) for x in args["hidden"].split(","))
    return Config(**{k: v for k, v in args.items() if k in Config.__dataclass_fields__})


if __name__ == "__main__":
    train(parse_args())
