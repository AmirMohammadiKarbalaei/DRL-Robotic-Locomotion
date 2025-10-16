import torch

import torch.nn as nn

# functional API (should be more similar to KERAS)
import torch.nn.functional as F 

import numpy as np

import random

import torch.optim as optimiser

# adding back RunningNormalization
class RunningNormalization:
    # Algorithm 2 from https://arxiv.org/abs/2411.15370
    def __init__(self, shape, eps=1e-5):
        self.mean = np.zeros(shape, 'float64') # mu
        self.var = np.ones(shape, 'float64') # sigma
        self.count = eps # Use eps to avoid division by zero # n


    
    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        # Formulas are pasted from the paper
        # count update # n ← n + 1
        tot_count = self.count + batch_count 
        # δ ← X − µ
        # diff betweeen new sampel and reunning mean
        delta = batch_mean - self.mean

        #update the running mean
        #µ ← µ + δ / n
        self.mean = self.mean + delta * batch_count / tot_count

        #µ ← µ + δ · δ2
        m_a = self.var * self.count
        m_b = batch_var * batch_count

        # δ2 ← X − µ
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count

        #σ ← µ / n
        self.var = M2 / tot_count
        self.count = tot_count

    #Xnorm ← δ2 / σ
    def normalise(self, x):
        # Normalize x using the running mean and variance
        # Clip std dev to avoid division by small numbers
        return (x - self.mean) / np.sqrt(self.var + 1e-8)

    def get_stats(self):
        return {'mean': self.mean, 'var': self.var, 'count': self.count}

    def set_stats(self, stats):
        self.mean = stats['mean']
        self.var = stats['var']
        self.count = stats['count']



class DDPG:


    """
    This class should expose functionality that allows us to follow the folowing 
    (Repeated per episode until termination)
    1. Select Action according to policy and noise (done in select_action())
    2. Execute action and observe reward (done in training loop)
    3. Store Transition (store_transition)
    
    
    
    
    """
    
    # defaults mostly chosen based off stable baseline's defaults...
    def __init__(self, num_state_dims, num_action_dims, max_action,
                 actor_learning_rate=1e-4, critic_learning_rate=1e-3,
                 discount_factor=0.98, soft_update_rate = 0.005, buffer_size = 300000,
                 batch_size=256, noise_std=0.1, seed=5, use_OAI_warmup=False, warmup_steps = 10000,
                 update_every=1, gradient_steps=1
                 ):
        
        # save passed hyperparams
        self.hyperparams = locals().copy()
        # remove self object (pointless to store)
        del self.hyperparams['self']
        print(f"DDPG has set self.hyperparams = {self.hyperparams}")

        # determine if we use openai's extension found in their spinning up documentation (a warmup phase)
        # TODO:: CITE PROPERLY (https://spinningup.openai.com/en/latest/algorithms/ddpg.html)
        self.use_OAI_warmup = use_OAI_warmup

        # used to track how many training steps we've used...
        self.total_steps = 0
        self.warmup_steps = warmup_steps

        self.num_state_dims = num_state_dims
        self.num_action_dims = num_action_dims
        self.max_action = max_action
        self.batch_size = batch_size
        self.noise_std = noise_std
        self.discount_factor = discount_factor
        self.soft_update_rate = soft_update_rate
        
        # initialize actor networks:
        self.actor = Actor(num_state_dims, num_action_dims, max_action)
        self.actor_target = Actor(num_state_dims, num_action_dims, max_action)
        
        # we initialize this by giving it the actor's state network (its a copy)
        # the actor target network is just another actor that updates less (Dont fully understand why??? TODO make sure understanding is good)
        self.actor_target.load_state_dict(self.actor.state_dict())

        # adam as standard optimizer for ML.
        self.actor_optimizer = optimiser.Adam(self.actor.parameters(), lr=actor_learning_rate)

        # Initializer Critic networks...
        self.critic = Critic(num_state_dims, num_action_dims)
        self.critic_target = Critic(num_state_dims, num_action_dims)
        
        # same logic for Actor
        self.critic_target.load_state_dict(self.critic.state_dict())

        # adam as standard optimizer for ML at this point....
        self.critic_optimizer = optimiser.Adam(self.critic.parameters(), lr=critic_learning_rate)

        # Should make this more portable (USE GPU WHEN AVAILABLE....)
        if torch.cuda.is_available():          device = torch.device("cuda")
        elif torch.backends.mps.is_available(): device = torch.device("mps") 
        else:                                   device = torch.device("cpu")
        self.device = device
        print(f"Using device: {self.device}")
        
        # Should correctly move networks to device now
        self.actor.to(self.device)
        self.actor_target.to(self.device)
        self.critic.to(self.device)
        self.critic_target.to(self.device)

        self.replay_buffer =  CircularReplayBuffer(buffer_size, num_state_dims, num_action_dims, seed)



        # seed the random number generator
        self.rng_seed = np.random.default_rng(seed)


        # ADDING decaying noise to counteract large variation in performance between episodes...
        self.noise_std = noise_std
        self.current_noise_std = noise_std 
        self.min_noise = 0.05
        # this should probably be exposed as a hyperparam  
        self.total_decay_steps = 400000
        self.noise_decay = (noise_std - self.min_noise) / self.total_decay_steps
        self.state_norm = RunningNormalization(shape=num_state_dims)
        self.update_every = update_every
        self.gradient_steps = gradient_steps #gradientsteps>1 is less common in pure DDPG than TD3

    # state -> action, includes noise by default (as normal for DDPG (link to why))
    def select_action(self, state, noise=True):
        
        # OAI's spinning up modification
        # 1. choose a random action at the start of training
        # - The whole point of this is to 
        if self.use_OAI_warmup and self.total_steps < self.warmup_steps:
            self.total_steps += 1

            # uniformly distributed to reduce bias...
            return np.random.uniform(-self.max_action, self.max_action, size=self.num_action_dims)
        self.total_steps += 1 # im asssuming here you want decay based on calls to select_action
        state_normalized = self.state_norm.normalise(state)
        self.actor.eval()
        
        # handle states directly using unsqueeze (preventing batch of 1 size issues.)
        state_tensor = torch.FloatTensor(state_normalized).unsqueeze(0).to(self.device) #old method wont work because we are using normalized states
        
    
        action = self.actor(state_tensor).detach()
        if self.device.type == "mps" or self.device.type == "cuda":
            action = action.cpu()
        action = action.numpy()[0]

        # train just does the backprop...
        self.actor.train()

        # zero meaned guassian noise, this is different to the paper but easier to implement as a start..
        if noise:
            # 1. have to apply noise decay before using self.noise_std
            # 2. ensure that the noise std does not go below the minimum threshold

        # decay noise over time:
        # If noise will be above min_noise decay it, if not leave it as it is.
        # This should reduce the variance due to noise later in training...

            self.noise_std = max(self.noise_std - self.noise_decay, self.min_noise)
            # 3. add noise using the potentially updated (decayed) std dev
            action_noise = np.random.normal(0, self.noise_std, size=self.num_action_dims)
            action += action_noise

        # clip action to valid range (-1 to 1 in our case)
        return np.clip(action, -self.max_action, self.max_action)

    # wrapper to ensure that transitions are properly added
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)


    # to train we follow the pseudocode (From original DDPG paper) as below:
    
    def train_step(self):

        # dont train withotu samples
        if self.replay_buffer.size < self.batch_size:
            return  
        

        #looped for gradient steps
        for _ in range(self.gradient_steps):
            batch = self.replay_buffer.random_sample(self.batch_size)

            states_norm = self.state_norm.normalise(batch["states"])
            next_states_norm = self.state_norm.normalise(batch["next_states"])


            
        # convert our batch (from circular replay buffer to torch tensors (so we can use pytorch and the networks.))
        # the .to(self.device) ensures that this will run on GPU if possible (cuda installed and works on device ect)
            # im changing to use normalized states
            state_batch = torch.FloatTensor(states_norm).to(self.device)
            action_batch = torch.FloatTensor(batch["actions"]).to(self.device)
            reward_batch = torch.FloatTensor(batch["rewards"]).to(self.device)
            # next_state_batch = torch.FloatTensor(batch["next_states"]).to(self.device)
            next_state_batch = torch.FloatTensor(next_states_norm).to(self.device)
            done_batch = torch.FloatTensor(batch["done"]).to(self.device)

            # update our critic networks
            # compute target Q-value using actor_target and critic_target networks

            # these networks just do soft updates 
            with torch.no_grad():
                next_action_batch = self.actor_target(next_state_batch)
                target_q = self.critic_target(next_state_batch, next_action_batch)
                # q-value update with bellellman equation: 
                y = reward_batch + (1 - done_batch) * self.discount_factor * target_q

            # get the current Q-value from the critic network
            current_q = self.critic(state_batch, action_batch)

            # compute mse loss for critic 
            # TODO:: Try figure out which is best for this task? (MAE might be better)
            critic_loss = F.mse_loss(current_q, y)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            # (Regular Machine Learning) 
            # compute loss and  maximize the expected Q value (or minimize the negative Q value)
            actor_loss = -self.critic(state_batch, self.actor(state_batch)).mean()
        
            # decouple tensors so its faster to compute
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # this soft update prevents overshooting hopefully (explained in paper)
            self.soft_update(self.actor, self.actor_target)
            self.soft_update(self.critic, self.critic_target)

    
    # Perform a soft update of target network parameters: (soft update is tau in papers...)
    #     THETA_target = soft_update * THETA_source + (1 - soft_update) * THETA_target
    def soft_update(self, source_net, target_net):

        # these are tensors so need to be converted to lists...
        target_params = list(target_net.parameters())
        source_params = list(source_net.parameters())

        # Loop through indices of parameters.
        for i in range(len(target_params)):
            # Get the corresponding parameters from the target and source networks.
            target_param = target_params[i]
            source_param = source_params[i]

            # compute the updated parameter value.
            # do the soft update (target = t(soft_update_rate) * source_param + (1-t)*target_param)
            updated_value = self.soft_update_rate * source_param.data + (1 - self.soft_update_rate) * target_param.data

            target_param.data.copy_(updated_value)

    
    # save model stuff to dicts (as standard for composite models using pytorch)
    def save_model(self, filepath="./default_model_path", rewards_history = []):
        # unecessary?
        self.rewards_history = rewards_history
        
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            # saving hyperparams
            "hyperparams": self.hyperparams,
            # saving rewards history (defaults to [])
            "rewards_history": rewards_history,
            "state_norm_stats": self.state_norm.get_stats(), #save stats
        }
        torch.save(checkpoint, filepath)
    
    # load model stuff to dicts (as standard for composite models using pytorch)
    def load_model(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.state_norm.set_stats(checkpoint['state_norm_stats']) #loaeded stats
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])

        self.rewards_history = checkpoint.get("rewards_history",[])
        self.hyperparams = checkpoint.get("hyperparams", None)

    @classmethod
    def load_from_filepath(cls,filepath):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        checkpoint = torch.load(filepath, map_location=device,weights_only=False)
        loaded_hyperparams = checkpoint.get("hyperparams", None)
        
        # pass as kwargs..
        ddpg_agent = cls(**loaded_hyperparams)

        ddpg_agent.actor.load_state_dict(checkpoint['actor_state_dict'])
        ddpg_agent.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        ddpg_agent.critic.load_state_dict(checkpoint['critic_state_dict'])
        ddpg_agent.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        ddpg_agent.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        ddpg_agent.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])

        # load rewards history..
        ddpg_agent.rewards_history = checkpoint.get("rewards_history",[])

        return ddpg_agent

# just a neural network...
# this should take in States -> Actions ()
class Actor(nn.Module):

    # TODO:: possibly expose network architecture as hyperparams that can be tuned
    def __init__(self,num_state_dims,  num_action_dims, max_action):
        # we call the parent to ensure we do the pytorch NN setup, and can 
        super(Actor, self).__init__()
        # two params for these are in/out features
        layer1_outfeatures = 256  
        layer2_outfeatures = 256


        self.layer1 = nn.Linear(num_state_dims,layer1_outfeatures)
        
        # batchnorm added to try stabilize training (hopefully)
        # This was also in the original DDPG paper.
        # self.batchNorm1 = nn.BatchNorm1d(layer1_outfeatures) #this does nothing since its not called in forward

        self.layer2 = nn.Linear(layer1_outfeatures, layer2_outfeatures)
        # self.batchNorm2 = nn.BatchNorm1d(layer2_outfeatures) #this does nothing since its not called in forward

        
        self.layer3 = nn.Linear(layer2_outfeatures, num_action_dims)

        self.max_action = max_action

    # we only expose forward as the other functions are exposed in the superclass....
    def forward(self, state):
        # functional api similar to keras (layer = relu()(layer))
        l = F.relu(self.layer1(state))
        l = F.relu(self.layer2(l))

        # tanh like regular ML just gets our action in the range -1 to 1 (which should be the max or min increase in a limb's position)
        action = self.max_action * torch.tanh(self.layer3(l))

        return action


# also just a neural network... But different to Actior this is our function approximation of the Q-table...
# this should take in state,action pair -> Q-value estimate (from similar state action pairs (the approximation part))
class Critic(nn.Module):
     # TODO:: possibly expose network architecture as hyperparams that can be tuned
    def __init__(self,num_state_dims,  num_action_dims):
    # we call the parent to ensure we do the pytorch NN setup, and can 
        super(Critic, self).__init__()

        # two params for these are in/out features (HYPERPARAMETERS)
        layer1_outfeatures = 256  
        layer2_outfeatures = 256
        
        self.layer1 = nn.Linear(num_state_dims+num_action_dims,layer1_outfeatures)
        # self.batchNorm1 = nn.BatchNorm1d(layer1_outfeatures) #this does nothing since its not called in forward

        self.layer2 = nn.Linear(layer1_outfeatures, layer2_outfeatures)
        # self.batchNorm2 = nn.BatchNorm1d(layer2_outfeatures) #this does nothing since its not called in forward

        # different to actor: One output (A Q-value) instead of actions (N-hot as multiple actions allowed...)
        self.layer3 = nn.Linear(layer2_outfeatures, 1)

        

    # we only expose forward as the other functions are exposed in the superclass....
    def forward(self, state, action):
        # functional api similar to keras (layer = relu()(layer))

        # conCATenate the state and actions to become a single input tensor...
        # TODO::Check understanding to see if it should be this or the one commented below
        l = torch.cat([state,action], dim=1)
        # l = torch.cat(state,action)

        l = F.relu(self.layer1(l))
        l = F.relu(self.layer2(l))
        
        # instead of scaling by our max action (ACTOR), we just take the q-value (CRITIC) with no scaling
        # we basically dont care about scaling here because we want the real value of the Q-value...
        q_value = self.layer3(l)

        return q_value

# This is a piece that we need
#A replaybuffer, stores things in a series of numpy arrays
# the next location is an index that is the mod of the size 
# (overwrites the older stuff when max size is reached)
class CircularReplayBuffer():

    def __init__(self, max_size, num_state_dims, num_action_dims, rng_seed = 1):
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

    def add(self, current_state, current_action, reward, next_state, done):

        # update the [new_ptr] index in the buffer with all the values we need to store...
        self.state_buffer[self.new_ptr] = current_state
        self.action_buffer[self.new_ptr] = current_action
        self.reward_buffer[self.new_ptr] = reward
        self.next_state_buffer[self.new_ptr] = next_state
        
        # TODO:: add TD priority if needed....

        if done:
            print(f"added that we are done to the replaybuffer ")
        self.done[self.new_ptr] = done

        # update the new_ptr
        self.new_ptr = (self.new_ptr + 1) % self.max_size

        # dont increase the size beyond the maximum.
        self.size = self.size + 1 if self.size < self.max_size else self.size

        self.iteration+=1

    # we need batch updates for the DDPG, so this will return a random choice...
    # returns a seeded batch as a dict with states, actions, rewards, next_states, done...
    def random_sample(self, batch_size) -> dict:
        sample_idxs = self.seededRNG.sample(range(self.size), batch_size)

        batchInfo = {
            "states": self.state_buffer[sample_idxs],
            "actions": self.action_buffer[sample_idxs],
            "rewards": self.reward_buffer[sample_idxs],
            "next_states": self.next_state_buffer[sample_idxs],
            "done": self.done[sample_idxs],
        }

        return batchInfo

    def prioritized_replay_sample():
        raise Exception("NOT IMPLEMENTED, need to store TD information and implement this function to use!!!")
    
