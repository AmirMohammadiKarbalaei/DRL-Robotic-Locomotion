import torch

import torch.nn as nn

# functional API (should be more similar to KERAS)
import torch.nn.functional as F

import numpy as np

import random

import torch.optim as optimiser
from collections import deque


# TODO:: Use OAI's implementation


class OUNoise:
    # Ornstein-Uhlenbeck noise generator
    # allows for betetr exploration in continuous action spaces
    def __init__(self, size, mu=0, theta=0.15, sigma=0.2):
        self.size = size
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.size) * self.mu

    def reset(self):
        # reset noise to mean
        self.state = np.ones(self.size) * self.mu

    def sample(self):
        # get a sample from the noise
        # also updates the noise state
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(
            self.size
        )
        self.state += dx
        return self.state


class RunningNormalisation:
    # online normalisation of inputs using Welford's algorithm
    # its memory efficient because it maintains running values of mean and std

    def __init__(self, shape):
        # first initialise the running values
        self.mean = np.zeros(shape)
        self.std = np.ones(shape)
        self.count = 0
        self.eps = 1e-4

    def update(self, x):
        # batch stats
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        # update running values
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * batch_count / (self.count + batch_count)
        # update std using Welford's algorithm
        m_a = self.std**2 * self.count
        m_b = batch_var * batch_count
        M2 = (
            m_a + m_b + delta**2 * self.count * batch_count / (self.count + batch_count)
        )
        # we use a numerical stability trick to avoid division by zero
        self.std = np.sqrt(M2 / (self.count + batch_count) + self.eps)

        self.count += batch_count

    def normalise(self, x):
        # normalises the input using the running mean and std
        return (x - self.mean) / self.std


class TD3:
    """
    This class should expose functionality that allows us to follow the folowing
    (Repeated per episode until termination)
    1. Select Action according to policy and noise (done in select_action())
    2. Execute action and observe reward (done in training loop)
    3. Store Transition (store_transition)
    4. Sample random minibatch from replay buffer (done in train_step())
    5. Update critics (done in train_step())
    6. Delayed policy updates (every 2 steps)




    """

    # defaults mostly chosen based off stable baseline's defaults plus the small grid search i did
    def __init__(
        self,
        num_state_dims,
        num_action_dims,
        max_action,
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        discount_factor=0.99,
        soft_update_rate=0.0005,
        buffer_size=1000000,
        batch_size=256,
        noise_type="ou",
        noise_std=0.2,
        seed=5,
        use_OAI_warmup=True,
        warmup_steps=25000,
        policy_delay=2,
        target_policy_noise=0.1,
        target_noise_clip=0.2,
        save_rewards_history=True,
    ):
        # determine if we use openai's extension found in their spinning up documentation (a warmup phase)
        # TODO:: CITE PROPERLY (https://spinningup.openai.com/en/latest/algorithms/ddpg.html)
        self.use_OAI_warmup = use_OAI_warmup

        # used to track how many training steps we've used...
        self.total_steps = 0
        self.warmup_steps = warmup_steps
        self.save_rewards_history = save_rewards_history

        self.num_state_dims = num_state_dims
        self.num_action_dims = num_action_dims
        self.max_action = max_action
        self.batch_size = batch_size
        self.noise_std = noise_std
        self.discount_factor = discount_factor
        self.soft_update_rate = soft_update_rate

        # history of all rewards
        if self.save_rewards_history:
            self.rewards_history = []

        # initialise actor networks:
        self.actor = Actor(num_state_dims, num_action_dims, max_action)
        self.actor_target = Actor(num_state_dims, num_action_dims, max_action)

        # we initialise this by giving it the actor's state network (its a copy)
        # the actor target network is just another actor that updates less (Dont fully understand why??? TODO make sure understanding is good)
        self.actor_target.load_state_dict(self.actor.state_dict())

        # adam as standard optimizer for ML.
        self.actor_optimizer = optimiser.Adam(
            self.actor.parameters(), lr=actor_learning_rate
        )

        # initialiser Critic networks...
        self.critic = Critic(num_state_dims, num_action_dims)
        self.critic_target = Critic(num_state_dims, num_action_dims)

        # same logic for Actor
        self.critic_target.load_state_dict(self.critic.state_dict())

        # for TD3, add a second critic network and its target
        self.critic2 = Critic(num_state_dims, num_action_dims)
        self.critic2_target = Critic(num_state_dims, num_action_dims)
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.critic2_optimizer = optimiser.Adam(
            self.critic2.parameters(), lr=critic_learning_rate
        )

        # adam as standard optimizer for ML at this point....
        self.critic_optimizer = optimiser.Adam(
            self.critic.parameters(), lr=critic_learning_rate
        )

        self.replay_buffer = CircularReplayBuffer(
            buffer_size, num_state_dims, num_action_dims, seed
        )

        # should make this more portable (USE GPU WHEN AVAILABLE....)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # should correctly move networks to device now
        self.actor.to(self.device)
        self.actor_target.to(self.device)
        self.critic.to(self.device)
        self.critic_target.to(self.device)

        self.critic2.to(self.device)
        self.critic2_target.to(self.device)

        # seed the random number generator
        self.rng_seed = np.random.default_rng(seed)

        # add decaying noise to counteract large variation in performance between episodes...
        self.noise_std = noise_std
        self.current_noise_std = noise_std
        self.min_noise = 0.05
        # this should probably be exposed as a hyperparam
        self.total_decay_steps = 400000
        self.noise_decay = (noise_std - self.min_noise) / self.total_decay_steps

        # TD3 features
        self.policy_delay = policy_delay
        self.target_policy_noise = target_policy_noise * max_action
        self.target_noise_clip = target_noise_clip * max_action
        self.min_policy_noise = 0.1 * max_action
        self.actor_update_counter = 0
        self.episode_counter = 0

        # initialise OU noise and normalisation
        self.noise_type = noise_type
        self.ou_noise = OUNoise(num_action_dims) if noise_type == "ou" else None
        self.state_norm = RunningNormalisation(num_state_dims)
        self.reward_norm = RunningNormalisation(1)

    # state -> action, includes noise by default (as normal for DDPG (link to why))
    def select_action(self, state, noise=True):
        if self.use_OAI_warmup and self.total_steps < self.warmup_steps:
            self.total_steps += 1
            return np.random.uniform(
                -self.max_action, self.max_action, size=self.num_action_dims
            )

        # normalise state
        normalised_state = self.state_norm.normalise(state)

        with torch.no_grad():
            self.actor.eval()  # set to eval mode
            state_tensor = (
                torch.FloatTensor(normalised_state).unsqueeze(0).to(self.device)
            )
            action = self.actor(state_tensor).cpu().numpy()[0]
            self.actor.train()  # back to training mode

        if noise:
            if self.noise_type == "ou" and self.ou_noise is not None:
                noise_scale = max(0.1, 1 - self.total_steps / self.total_decay_steps)
                noise = self.ou_noise.sample() * noise_scale
            else:
                noise = np.random.normal(0, self.noise_std, size=self.num_action_dims)
            action += noise

        return np.clip(action, -self.max_action, self.max_action)

    # wrapper to ensure that transitions are properly added
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    # to train we follow the pseudocode (From original DDPG paper) as below plus the improvements from TD3:

    def train_step(self):
        if self.replay_buffer.size < self.batch_size:
            return

        batch = self.replay_buffer.random_sample(self.batch_size)

        # normalise states and rewards
        state_batch = torch.FloatTensor(batch["states"]).to(self.device)
        next_state_batch = torch.FloatTensor(batch["next_states"]).to(self.device)
        action_batch = torch.FloatTensor(batch["actions"]).to(self.device)
        reward_batch = (
            torch.FloatTensor(batch["rewards"]).reshape(-1, 1).to(self.device)
        )
        done_batch = torch.FloatTensor(batch["done"]).to(self.device)

        # scale rewards for better stability
        reward_scale = 0.1
        reward_batch = reward_batch * reward_scale

        with torch.no_grad():
            next_action_batch = self.actor_target(next_state_batch)

            noise = torch.randn_like(next_action_batch) * self.target_policy_noise
            noise = torch.clamp(noise, -self.target_noise_clip, self.target_noise_clip)
            next_action_batch = torch.clamp(
                next_action_batch + noise, -self.max_action, self.max_action
            )

            target_q1 = self.critic_target(next_state_batch, next_action_batch)
            target_q2 = self.critic2_target(next_state_batch, next_action_batch)
            target_q = torch.min(target_q1, target_q2)

            # add Q-value penalty based on disagreement
            # this is not in the original TD3 paper but is a good idea to add to reduce overestimation bias
            # this is a simple penalty based on the difference between the two q values
            q_penalty = 0.1 * torch.abs(target_q1 - target_q2)
            target_q = target_q - q_penalty

            # bellman backup with reward scaling
            y = reward_batch + (1 - done_batch) * self.discount_factor * target_q

        # update critics with gradient clipping
        current_q1 = self.critic(state_batch, action_batch)
        critic_loss1 = F.mse_loss(current_q1, y)

        self.critic_optimizer.zero_grad()
        critic_loss1.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        current_q2 = self.critic2(state_batch, action_batch)
        critic_loss2 = F.mse_loss(current_q2, y)

        self.critic2_optimizer.zero_grad()
        critic_loss2.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), max_norm=1.0)
        self.critic2_optimizer.step()

        # delayed policy updates
        if self.actor_update_counter % self.policy_delay == 0:
            # actor update with regularisation
            actor_actions = self.actor(state_batch)
            actor_loss = -self.critic(state_batch, actor_actions).mean()

            # action regularisation to penalise large actions
            actor_loss += 0.001 * (actor_actions**2).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
            self.actor_optimizer.step()

            # soft update target networks
            self.soft_update(self.actor, self.actor_target)
            self.soft_update(self.critic, self.critic_target)
            self.soft_update(self.critic2, self.critic2_target)

        self.actor_update_counter += 1

    # perform a soft update of target network parameters: (soft update is tau in papers...)
    #     THETA_target = soft_update * THETA_source + (1 - soft_update) * THETA_target
    def soft_update(self, source_net, target_net):
        # these are tensors so need to be converted to lists...
        target_params = list(target_net.parameters())
        source_params = list(source_net.parameters())

        # loop through indices of parameters.
        for i in range(len(target_params)):
            # get the corresponding parameters from the target and source networks.
            target_param = target_params[i]
            source_param = source_params[i]

            # compute the updated parameter value.
            # do the soft update (target = t(soft_update_rate) * source_param + (1-t)*target_param)
            updated_value = (
                self.soft_update_rate * source_param.data
                + (1 - self.soft_update_rate) * target_param.data
            )

            target_param.data.copy_(updated_value)

    # save model stuff to dicts (as standard for composite models using pytorch)
    def save_model(self, filepath="./default_model_path"):
        checkpoint = {
            "actor_state_dict": self.actor.state_dict(),
            "actor_target_state_dict": self.actor_target.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "critic_target_state_dict": self.critic_target.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "critic2_state_dict": self.critic2.state_dict(),
            "critic2_target_state_dict": self.critic2_target.state_dict(),
            "critic2_optimizer_state_dict": self.critic2_optimizer.state_dict(),
        }
        if self.save_rewards_history:
            checkpoint["rewards_history"] = self.rewards_history

        torch.save(checkpoint, filepath)

    # load model stuff to dicts (as standard for composite models using pytorch)
    def load_model(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.actor_target.load_state_dict(checkpoint["actor_target_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        self.rewards_history = checkpoint.get("rewards_history", [])

    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, "ou_noise") and self.ou_noise is not None:
            self.ou_noise.reset()
        self.actor_update_counter = 0  # Reset counter during cleanup
        self.episode_counter = 0


# just a neural network...
# this should take in States -> Actions ()
class Actor(nn.Module):
    def __init__(self, num_state_dims, num_action_dims, max_action):
        super(Actor, self).__init__()

        self.l1 = nn.Linear(num_state_dims, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, num_action_dims)

        self.max_action = max_action
        self._init_weights()

    def _init_weights(self):
        for layer in [self.l1, self.l2, self.l3]:
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            layer.bias.data.zero_()
        # Final layer init
        nn.init.uniform_(self.l3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.l3.bias, -3e-3, 3e-3)

    def forward(self, state):
        x = F.relu(self.l1(state))
        x = F.relu(self.l2(x))
        return self.max_action * torch.tanh(self.l3(x))


# also just a neural network... But different to Actior this is our function approximation of the Q-table...
# this should take in state,action pair -> Q-value estimate (from similar state action pairs (the approximation part))
class Critic(nn.Module):
    def __init__(self, num_state_dims, num_action_dims):
        super(Critic, self).__init__()

        self.l1 = nn.Linear(num_state_dims + num_action_dims, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)

        self._init_weights()

    def _init_weights(self):
        for layer in [self.l1, self.l2]:
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            layer.bias.data.zero_()
        nn.init.uniform_(self.l3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.l3.bias, -3e-3, 3e-3)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        return self.l3(x)


# this is what we need to implement PER
# sumtree class is just a tree like data structure
# each node is the sum of its children
# NOTE: tried to use it for PER but it broke the code so left it out for now
# TODO: Implement PER with this class
class SumTree:
    # initialise the sumtree with a size of the trees (capacity)
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        # updates the parent nodes recursively
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        # retrieves the index of the leaf node with the given sum (s)
        left = 2 * idx + 1
        right = left + 1
        # if we are at leaf node just return the index
        if left >= len(self.tree):
            return idx
        # decide which child to go to based on the sum
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        # returns sum of all priorities in the tree
        return self.tree[0]

    def add(self, p, data):
        # adds a new experience to the tree
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)

        # we need to update the index of the next leaf node if we have filled the tree ( similar to a circular buffer)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx, p):
        # updates the priority of the exprinces we have
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        # fetches the experience with the given sum (s)
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[dataIdx]


# this is a piece that we need
# a replaybuffer, stores things in a series of numpy arrays
# the next location is an index that is the mod of the size
# (overwrites the older stuff when max size is reached)
class CircularReplayBuffer:
    def __init__(
        self, max_size, num_state_dims, num_action_dims, rng_seed=1, alpha=0.6, beta=0.4
    ):
        self.max_size = max_size

        # we start with nothing in the circular buffer...
        self.size = 0
        # "pointer" to the index of the next thing to add in the buffer (will wrap-around so wont allways be size)
        self.new_ptr = 0

        # these are just records of values at each timestep, so will need number to be max_size*dimensions_to_measure
        # (the numbner of limbs/position stuff stored)
        self.state_buffer = np.zeros((max_size, num_state_dims))
        self.action_buffer = np.zeros((max_size, num_action_dims))
        self.reward_buffer = np.zeros((max_size, 1))
        self.next_state_buffer = np.zeros((max_size, num_state_dims))

        # just stores if we are done (Check with group, I think this environment has no end???)
        self.done = np.zeros((max_size, 1))

        # number of times we have updated this (for debug)
        self.iteration = 0

        # class has its own random
        self.seededRNG = random.Random(rng_seed)

        self.alpha = alpha  # Priority exponent
        self.beta = beta  # Importance sampling exponent
        self.beta_increment = 0.001
        self.epsilon = 1e-6  # Small constant to prevent zero priority
        self.max_priority = 1.0

        # initialise SumTree for prioritized replay
        self.tree = SumTree(max_size)

    def add(self, current_state, current_action, reward, next_state, done):
        transition = (current_state, current_action, reward, next_state, done)
        max_p = np.max(self.tree.tree[-self.tree.capacity :])
        if max_p == 0:
            max_p = self.max_priority
        self.tree.add(max_p, transition)

        self.size = min(self.size + 1, self.max_size)
        self.iteration += 1

    def update_priorities(self, indices, td_errors):
        priorities = (np.abs(td_errors) + self.epsilon) ** self.alpha
        for idx, priority in zip(indices, priorities):
            self.tree.update(idx, priority)

    def random_sample(self, batch_size):
        batch = []
        indices = np.zeros(batch_size, dtype=np.int32)
        priorities = np.zeros(batch_size, dtype=np.float32)
        segment = self.tree.total() / batch_size

        self.beta = min(1.0, self.beta + self.beta_increment)

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            idx, p, data = self.tree.get(s)

            indices[i] = idx
            priorities[i] = p
            batch.append(data)

        # Compute importance sampling weights
        samples_p = priorities / self.tree.total()
        weights = (self.size * samples_p) ** (-self.beta)
        weights /= weights.max()

        states = np.vstack([b[0] for b in batch])
        actions = np.vstack([b[1] for b in batch])
        rewards = np.vstack([b[2] for b in batch])
        next_states = np.vstack([b[3] for b in batch])
        dones = np.vstack([b[4] for b in batch])

        return {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "next_states": next_states,
            "done": dones,
            "indices": indices,
            "weights": weights,
        }
