import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from copy import deepcopy

# mps/cuda/cpu
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using mps")
else:
    device = torch.device("cpu")
    print("Using cpu")

# actor
# will be outputting params for squashed gaussian
# it should handle tanh squashing and will be computing  log probab INCLUDING the JACOBIAN TERM (https://arxiv.org/abs/1801.01290)
# log(p(a))=log(p(u)) - sum(log(1-tanh(u)^2))      -1
# u= presquashed action
# a=tanh(u)
# da/du = 1-tanh(u)^2 (this is space squished)      -2
# putting 2 into 1
# log(p(a))=log(p(u)) - sum(log(da/du))
#          =log(p(u)) - sum(log(1-tanh(u)^2))
# u = actionPreSquash
# a = torch.tanh(u)
# squashCorrection = 1 - a.pow(2)
# safesquash = squashCorrection + e
# logdetjacobian=torch.log(squashCorrection)
# logdetjacobiansum=logdetjacobiansum over all action dimensions
# then subtract the jacobian log determinant
# which gives logProb = logprob-torch.log(1-torch.tanh(actionPreSquash).pow(2) + EPSILON).sum(axis=-1)
# log(p(a)) will initially be the presquashed action
# so
# mlp arch: 256, 256
# TODO: after critic update:
# freeze the gradient for the critic temp
# get log porbbas ffrom current actor
# get q values
# calculate loss values
# TODO: eqautiin
# backprop hopefully
# unfreeze
logstdMax = 2
logstdMin = -20
EPSILON = 1e-6  # TODO: check if this is fine


class Actor(nn.Module):
    def __init__(self, obsDim, actDim, hiddenDim=256, actLimit=1.0):
        super().__init__()
        self.actLimit = actLimit

        self.net = nn.Sequential(
            nn.Linear(obsDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, hiddenDim),
            nn.ReLU(),
        )
        self.muLayer = nn.Linear(hiddenDim, actDim)
        self.logStdLayer = nn.Linear(hiddenDim, actDim)

    def forward(self, obs, deterministic=False, withLogProb=True):
        netOut = self.net(obs)
        mu = self.muLayer(netOut)
        logStd = self.logStdLayer(netOut)

        logStd = torch.clamp(logStd, logstdMin, logstdMax)
        std = torch.exp(logStd)

        policyDistribution = Normal(mu, std)

        if deterministic:
            actionPreSquash = mu
        else:
            actionPreSquash = policyDistribution.rsample()

        logProb = None
        if withLogProb:
            logProb = policyDistribution.log_prob(actionPreSquash).sum(axis=-1)

            logProb -= torch.log(1 - torch.tanh(actionPreSquash).pow(2) + EPSILON).sum(
                axis=-1
            )
            logProb = logProb.unsqueeze(-1)

        actionSquashed = torch.tanh(actionPreSquash)

        actionFinal = self.actLimit * actionSquashed

        return actionFinal, logProb


# critic
# 2 q networks to reduce overestimation bias ()
# will take state action pairs and ouput a single q value
# mlp arch: 256, 256
class Critic(nn.Module):
    def __init__(self, obsDim, actDim, hiddenDim=256):
        super().__init__()

        self.q1 = nn.Sequential(
            nn.Linear(obsDim + actDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, 1),
        )

        self.q2 = nn.Sequential(
            nn.Linear(obsDim + actDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, 1),
        )

    def forward(self, obs, act):
        stateAction = torch.cat([obs, act], dim=-1)
        q1Value = self.q1(stateAction)
        q2Value = self.q2(stateAction)
        return q1Value, q2Value


# TODO: update function. it has to take samplex experice and update the agent
# get data from replay buffer
# calculate the q values
# Plan to calculate the q values:
# first get next action
# log the probability from current actor
# get q cvalues from and get the next action
# take the MINIMUM of the two q values
# (TODO: confirm if below is correct)
# subtract the scaled entropy term
# if tuning is done, make sure to get the alpha term
# calculate bellman
# makre sure reward and done can be broadcasted
# get the q values from the critic
# calculate the loss between the q values and the target
# TODO: confirm if back prop has to be done to upate the critic
# main sac
# fixed alpha is compulsory. automatic entropy tuning will be done if able to make it work  (https://arxiv.org/abs/1812.05905)
class SAC:
    def __init__(
        self,
        obsDim,
        actDim,
        actLimit,
        hiddenDim=256,
        policyLr=3e-4,
        qLr=3e-4,
        alphaLr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        autoEntropyTuning=True,
        targetEntropy=None,
    ):
        # store hyperparams..
        self.hyperparams = locals().copy()
        # remove self object (pointless to store)
        del self.hyperparams['self']
        print(f"self.hyperparams = {self.hyperparams}")


        # gamma is discount factor for future rewards
        # tau is coefficient for soft target network updates
        # alpha is entropy regularization coefficient
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.autoEntropyTuning = autoEntropyTuning

        self.actor = Actor(obsDim, actDim, hiddenDim, actLimit).to(device)
        self.critic = Critic(obsDim, actDim, hiddenDim).to(device)
        self.criticTarget = deepcopy(self.critic)

        for p in self.criticTarget.parameters():
            p.requires_grad = False

        self.actorOptimizer = optim.Adam(self.actor.parameters(), lr=policyLr)
        self.criticOptimizer = optim.Adam(self.critic.parameters(), lr=qLr)

        if self.autoEntropyTuning:
            if targetEntropy is None:
                self.targetEntropy = -float(actDim)
                print(f"entropy tuning autoamtic  {self.targetEntropy:.2f}")
            else:
                self.targetEntropy = float(targetEntropy)
                print(f"entropy tuning manually {self.targetEntropy:.2f}")

            self.logAlpha = torch.tensor(
                np.log(alpha), dtype=torch.float32, requires_grad=True, device=device
            )
            self.alphaOptimizer = optim.Adam([self.logAlpha], lr=alphaLr)
            self.alpha = self.logAlpha.exp().item()
        else:
            self.targetEntropy = None
            self.logAlpha = None
            self.alphaOptimizer = None
            print(f"Using fixed entropy coefficient (alpha): {self.alpha:.2f}")

        print("sac finished init")
    
    # to fix.. 
    def select_action(self, obs, deterministic=False):
        if isinstance(obs, np.ndarray):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        elif torch.is_tensor(obs) and obs.ndim == 1:
            obs = obs.unsqueeze(0).to(device)

        with torch.no_grad():
            action, _ = self.actor(obs, deterministic=deterministic, withLogProb=False)

        return action.squeeze(0).cpu().numpy()

    def update(self, batchData):
        obs = batchData["obs"]
        act = batchData["act"]
        rew = batchData["rew"].unsqueeze(-1)
        nextObs = batchData["nextObs"]
        done = batchData["done"].unsqueeze(-1)

        with torch.no_grad():
            nextAction, nextLogProb = self.actor(nextObs)

            # get next q values from the target critic networks
            q1TargetNext, q2TargetNext = self.criticTarget(nextObs, nextAction)
            minQTargetNext = torch.min(q1TargetNext, q2TargetNext)

            # calculate the target value, including entropy term
            # can be learned or fixed
            currentAlpha = (
                self.logAlpha.exp().item() if self.autoEntropyTuning else self.alpha
            )
            targetQValue = minQTargetNext - currentAlpha * nextLogProb
            y = rew + self.gamma * (1.0 - done) * targetQValue

        # q loss is mse between current q estimates and target y
        q1Current, q2Current = self.critic(obs, act)
        lossQ1 = F.mse_loss(q1Current, y)
        lossQ2 = F.mse_loss(q2Current, y)
        lossCritic = lossQ1 + lossQ2

        self.criticOptimizer.zero_grad()
        lossCritic.backward()
        self.criticOptimizer.step()

        # ive frozen the q networks for optimization
        for p in self.critic.parameters():
            p.requires_grad = False

        piAction, logProbPi = self.actor(obs)

        q1Pi, q2Pi = self.critic(obs, piAction)
        minQPi = torch.min(q1Pi, q2Pi)

        currentAlpha = (
            self.logAlpha.exp().item() if self.autoEntropyTuning else self.alpha
        )
        lossActor = (currentAlpha * logProbPi - minQPi).mean()

        self.actorOptimizer.zero_grad()
        lossActor.backward()
        self.actorOptimizer.step()

        # unfreeze
        for p in self.critic.parameters():
            p.requires_grad = True

        lossAlpha = torch.tensor(0.0).to(device)  # Default to 0 if not tuning
        if self.autoEntropyTuning:
            # we need the logProbPi to be close to targetEntropy.
            alphaLoss = -(
                self.logAlpha * (logProbPi + self.targetEntropy).detach()
            ).mean()

            self.alphaOptimizer.zero_grad()
            alphaLoss.backward()
            self.alphaOptimizer.step()
            self.alpha = self.logAlpha.exp().item()

        self._updateTargetNetworks()

        return lossCritic.item(), lossActor.item(), lossAlpha.item()

    def _updateTargetNetworks(self):
        with torch.no_grad():
            for paramMain, paramTarget in zip(
                self.critic.parameters(), self.criticTarget.parameters()
            ):
                paramTarget.data.mul_(1.0 - self.tau)
                paramTarget.data.add_(self.tau * paramMain.data)

    def save(self, filepath, rewards_history = []):
        checkpoint = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "critic_target_state_dict": self.criticTarget.state_dict(),
            "actor_optimizer_state_dict": self.actorOptimizer.state_dict(),
            "critic_optimizer_state_dict": self.criticOptimizer.state_dict(),
            "gamma": self.gamma,
            "tau": self.tau,
            "alpha": self.alpha,
            "autoEntropyTuning": self.autoEntropyTuning,
            # save rewards history and hyperparams
            "rewards_history" : rewards_history,
            "hyperparams": self.hyperparams
        }
        # TODO: check if hyperparameters should be saved

        if self.autoEntropyTuning:
            checkpoint["log_alpha"] = self.logAlpha
            checkpoint["alpha_optimizer_state_dict"] = self.alphaOptimizer.state_dict()
            checkpoint["target_entropy"] = self.targetEntropy

        torch.save(checkpoint, filepath)
        # print(f"Checkpoint saved to {filepath}")

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=device, weights_only=False)

        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.criticTarget.load_state_dict(checkpoint["critic_target_state_dict"])
        self.actorOptimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.criticOptimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])

        self.gamma = checkpoint.get("gamma", self.gamma)
        self.tau = checkpoint.get("tau", self.tau)
        self.alpha = checkpoint.get("alpha", self.alpha)
        self.autoEntropyTuning = checkpoint.get(
            "autoEntropyTuning", self.autoEntropyTuning
        )


        # What is this if statement... (refactor?)
        if self.autoEntropyTuning:
            if (
                "log_alpha" in checkpoint
                and hasattr(self, "logAlpha")
                and self.logAlpha is not None
            ):
                loaded_log_alpha = (
                    checkpoint["log_alpha"].to(device).requires_grad_(True)
                )
                # if u are using adam, optimizer's satte needs logaplha parameter.
                # reassigning might break the optimizer
                self.logAlpha.data.copy_(loaded_log_alpha.data)
            else:
                print("error here")

            if (
                "alpha_optimizer_state_dict" in checkpoint
                and hasattr(self, "alphaOptimizer")
                and self.alphaOptimizer is not None
            ):
                try:
                    self.alphaOptimizer.load_state_dict(
                        checkpoint["alpha_optimizer_state_dict"]
                    )
                except ValueError as e:
                    print(f"couldnt load")
            else:
                print("warning here")

            self.targetEntropy = checkpoint.get("target_entropy", self.targetEntropy)
            self.alpha = (
                self.logAlpha.exp().item() if self.logAlpha is not None else self.alpha
            )
        
        # load the rewards history and the saved hyperparams (if they exist...)
        self.rewards_history = checkpoint.get("rewards_history",[])
        self.hyperparams = checkpoint.get("hyperparams", None)

        print(f"checkpoint loaded")
        self.actor.train()
        self.critic.train()
        self.criticTarget.train()



    # new method (please check this..)
    @classmethod
    def load_from_filepath(cls,filepath):

        # manual check but should be equivalent to the one done in global scope...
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
        sac_agent = cls(**checkpoint['hyperparams'])

        sac_agent.actor.load_state_dict(checkpoint["actor_state_dict"])
        sac_agent.critic.load_state_dict(checkpoint["critic_state_dict"])
        sac_agent.criticTarget.load_state_dict(checkpoint["critic_target_state_dict"])
        sac_agent.actorOptimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        sac_agent.criticOptimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])

        # TODO:: check logic here... (replaced self with tqc_agent...)
        if sac_agent.autoEntropyTuning:
            if (
                "log_alpha" in checkpoint
                and hasattr(sac_agent, "logAlpha")
                and sac_agent.logAlpha is not None
            ):
                loaded_log_alpha = (
                    checkpoint["log_alpha"].to(device).requires_grad_(True)
                )
                # if u are using adam, optimizer's satte needs logaplha parameter.
                # reassigning might break the optimizer
                sac_agent.logAlpha.data.copy_(loaded_log_alpha.data)
            else:
                print("error here")

            if (
                "alpha_optimizer_state_dict" in checkpoint
                and hasattr(sac_agent, "alphaOptimizer")
                and sac_agent.alphaOptimizer is not None
            ):
                try:
                    sac_agent.alphaOptimizer.load_state_dict(
                        checkpoint["alpha_optimizer_state_dict"]
                    )
                except ValueError as e:
                    print(f"couldnt load")
            else:
                print("warning here")

            sac_agent.targetEntropy = checkpoint.get("target_entropy", sac_agent.targetEntropy)
            sac_agent.alpha = (
                sac_agent.logAlpha.exp().item() if sac_agent.logAlpha is not None else sac_agent.alpha
            )


        sac_agent.rewards_history = checkpoint.get("rewards_history",[])
        sac_agent.hyperparams = checkpoint.get("hyperparams", None)

        sac_agent.actor.train()
        sac_agent.critic.train()
        sac_agent.criticTarget.train()

        # hopefully this works..
        return sac_agent

