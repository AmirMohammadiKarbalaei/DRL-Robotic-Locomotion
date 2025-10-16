import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy

EPSILON = 1e-6


class QuantileCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=256, n_quantiles=25, n_critics=5):
        super().__init__()
        self.n_quantiles = n_quantiles
        self.n_critics = n_critics

        def build_net():
            return nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_quantiles),
            )

        self.q_nets = nn.ModuleList([build_net() for _ in range(n_critics)])

    def forward(self, obs, act):
        sa = torch.cat([obs, act], dim=-1)
        return [net(sa) for net in self.q_nets]


def quantile_huber_loss(predictions, targets, taus, kappa=1.0):
    pairwise_delta = targets.unsqueeze(1) - predictions.unsqueeze(2)
    abs_delta = pairwise_delta.abs()
    huber_loss = torch.where(
        abs_delta <= kappa,
        0.5 * pairwise_delta.pow(2),
        kappa * (abs_delta - 0.5 * kappa),
    )

    taus = taus.view(1, -1, 1)
    loss = (
        (torch.abs(taus - (pairwise_delta < 0).float()) * huber_loss)
        .mean(dim=2)
        .sum(dim=1)
        .mean()
    )
    return loss


class TQC:
    def __init__(
        self,
        obs_dim,
        act_dim,
        act_limit,
        hidden_dim=256,
        policy_lr=3e-4,
        q_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        auto_entropy_tuning=True,
        target_entropy=None,
        n_critics=5,
        n_quantiles=25,
        top_quantiles_to_drop=2,
    ):
        # save passed hyperparams
        self.hyperparams = locals().copy()
        # remove self object (pointless to store)
        del self.hyperparams["self"]
        print(f"self.hyperparams = {self.hyperparams}")

        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha

        # set device based on cuda availiabliity...
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using mps")
        else:
            self.device = torch.device("cpu")
            print("Using cpu")

        self.act_limit = act_limit
        self.auto_entropy_tuning = auto_entropy_tuning
        self.n_quantiles = n_quantiles
        self.top_quantiles_to_drop = top_quantiles_to_drop
        self.n_critics = n_critics

        # added to make work from both within src and 1 level up..
        try:
            from .SAC import Actor
        except ImportError:
            from SAC import Actor

        self.actor = Actor(obs_dim, act_dim, hidden_dim, act_limit).to(self.device)
        self.critic = QuantileCritic(
            obs_dim, act_dim, hidden_dim, n_quantiles, n_critics
        ).to(self.device)
        self.critic_target = deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=policy_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=q_lr)

        if self.auto_entropy_tuning:
            self.log_alpha = torch.tensor(
                np.log(alpha),
                dtype=torch.float32,
                requires_grad=True,
                device=self.device,
            )
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=policy_lr)
            self.target_entropy = (
                -float(act_dim) if target_entropy is None else target_entropy
            )
            self.alpha = self.log_alpha.exp().item()
        else:
            self.log_alpha = None
            self.alpha_optimizer = None
            self.target_entropy = None

    def select_action(self, obs, deterministic=False):
        if isinstance(obs, np.ndarray):
            obs = torch.as_tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        elif torch.is_tensor(obs) and obs.ndim == 1:
            obs = obs.unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, _ = self.actor(obs, deterministic=deterministic, withLogProb=False)
        return action.squeeze(0).cpu().numpy()

    def update(self, batch):
        obs, act, rew, next_obs, done = (
            batch["obs"],
            batch["act"],
            batch["rew"].unsqueeze(-1),
            batch["nextObs"],
            batch["done"].unsqueeze(-1),
        )

        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_obs)
            target_quantiles_all = self.critic_target(next_obs, next_action)

            all_quantiles = torch.cat(target_quantiles_all, dim=1)
            sorted_quantiles, _ = torch.sort(all_quantiles, dim=1)
            truncated = sorted_quantiles[
                :,
                : self.n_quantiles * self.n_critics
                - self.top_quantiles_to_drop * self.n_critics,
            ]
            target = truncated.mean(dim=1, keepdim=True) - self.alpha * next_log_prob
            target = rew + self.gamma * (1.0 - done) * target

        current_quantiles_all = self.critic(obs, act)
        taus = torch.linspace(
            0.0 + 1.0 / (2 * self.n_quantiles),
            1.0 - 1.0 / (2 * self.n_quantiles),
            self.n_quantiles,
        ).to(self.device)

        critic_loss = 0.0
        for q in current_quantiles_all:
            critic_loss += quantile_huber_loss(q, target.expand_as(q), taus)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = False

        pi_action, logp_pi = self.actor(obs)
        q_values_pi = self.critic(obs, pi_action)
        min_q = torch.stack([q.mean(dim=1) for q in q_values_pi], dim=1).min(
            dim=1, keepdim=True
        )[0]
        actor_loss = (self.alpha * logp_pi - min_q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        if self.auto_entropy_tuning:
            alpha_loss = -(
                self.log_alpha * (logp_pi + self.target_entropy).detach()
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp().item()
        else:
            alpha_loss = torch.tensor(0.0)

        self._update_target_networks()

        return critic_loss.item(), actor_loss.item(), alpha_loss.item()

    def _update_target_networks(self):
        with torch.no_grad():
            for param, target_param in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target_param.data.mul_(1 - self.tau)
                target_param.data.add_(self.tau * param.data)

    def save(self, filepath, rewards_history=[]):
        checkpoint = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "critic_target_state_dict": self.critic_target.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "gamma": self.gamma,
            "tau": self.tau,
            "alpha": self.alpha,
            "auto_entropy_tuning": self.auto_entropy_tuning,
            "n_quantiles": self.n_quantiles,
            "n_critics": self.n_critics,
            "top_quantiles_to_drop": self.top_quantiles_to_drop,
            # saving hyperparams
            "hyperparams": self.hyperparams,
            # saving rewards history (defaults to [])
            "rewards_history": rewards_history,
        }

        print(f"saved keys = {checkpoint.keys()}")

        if self.auto_entropy_tuning:
            checkpoint["log_alpha"] = self.log_alpha
            checkpoint["alpha_optimizer_state_dict"] = self.alpha_optimizer.state_dict()
            checkpoint["target_entropy"] = self.target_entropy

        torch.save(checkpoint, filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])

        self.gamma = checkpoint.get("gamma", self.gamma)
        self.tau = checkpoint.get("tau", self.tau)
        self.alpha = checkpoint.get("alpha", self.alpha)
        self.auto_entropy_tuning = checkpoint.get(
            "auto_entropy_tuning", self.auto_entropy_tuning
        )
        self.n_quantiles = checkpoint.get("n_quantiles", self.n_quantiles)
        self.n_critics = checkpoint.get("n_critics", self.n_critics)
        self.top_quantiles_to_drop = checkpoint.get(
            "top_quantiles_to_drop", self.top_quantiles_to_drop
        )

        # get rewards history (and hyperparams (though we cant really use them here))
        self.rewards_history = checkpoint.get("rewards_history", [])
        self.hyperparams = checkpoint.get("hyperparams", None)

        if self.auto_entropy_tuning:
            if "log_alpha" in checkpoint:
                loaded_log_alpha = (
                    checkpoint["log_alpha"].to(self.device).requires_grad_(True)
                )
                self.log_alpha.data.copy_(loaded_log_alpha.data)
            if "alpha_optimizer_state_dict" in checkpoint:
                self.alpha_optimizer.load_state_dict(
                    checkpoint["alpha_optimizer_state_dict"]
                )
            self.target_entropy = checkpoint.get("target_entropy", self.target_entropy)
            self.alpha = self.log_alpha.exp().item()

        self.actor.train()
        self.critic.train()
        self.critic_target.train()

    @classmethod
    def load_from_filepath(cls, filepath):

        if torch.cuda.is_available():
            device = torch.device("cuda")
            print("Using cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
            print("Using mps")
        else:
            device = torch.device("cpu")
            print("Using cpu")

        # have to specify weights_only = false as we are storing hyperparams...
        checkpoint = torch.load(filepath, map_location=device, weights_only=False)

        print(f"creating tqc_agent with hyperparams \n {checkpoint['hyperparams']}")

        # pass **kwargs
        tqc_agent = cls(**checkpoint["hyperparams"])

        tqc_agent.actor.load_state_dict(checkpoint["actor_state_dict"])
        tqc_agent.critic.load_state_dict(checkpoint["critic_state_dict"])
        tqc_agent.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        tqc_agent.actor_optimizer.load_state_dict(
            checkpoint["actor_optimizer_state_dict"]
        )
        tqc_agent.critic_optimizer.load_state_dict(
            checkpoint["critic_optimizer_state_dict"]
        )

        # TODO:: check logic here... (replaced self with tqc_agent...)
        if tqc_agent.auto_entropy_tuning:
            if "log_alpha" in checkpoint:
                loaded_log_alpha = (
                    checkpoint["log_alpha"].to(tqc_agent.device).requires_grad_(True)
                )
                tqc_agent.log_alpha.data.copy_(loaded_log_alpha.data)
            if "alpha_optimizer_state_dict" in checkpoint:
                tqc_agent.alpha_optimizer.load_state_dict(
                    checkpoint["alpha_optimizer_state_dict"]
                )
            tqc_agent.target_entropy = checkpoint.get(
                "target_entropy", tqc_agent.target_entropy
            )
            tqc_agent.alpha = tqc_agent.log_alpha.exp().item()

        tqc_agent.rewards_history = checkpoint.get("rewards_history", [])
        tqc_agent.hyperparams = checkpoint.get("hyperparams", None)

        tqc_agent.actor.train()
        tqc_agent.critic.train()
        tqc_agent.critic_target.train()

        # hopefully this works..
        return tqc_agent
