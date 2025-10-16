import numpy as np
import torch


# used in train.py
class ReplayBuffer:
    def __init__(self, capacity, obsDim, actDim):
        self.capacity = int(capacity)
        self.obsBuffer = np.zeros((self.capacity, obsDim), dtype=np.float32)
        self.nextObsBuffer = np.zeros((self.capacity, obsDim), dtype=np.float32)
        self.actBuffer = np.zeros((self.capacity, actDim), dtype=np.float32)
        self.rewBuffer = np.zeros(self.capacity, dtype=np.float32)
        self.doneBuffer = np.zeros(self.capacity, dtype=np.float32)
        self.ptr, self.size = 0, 0

    def push(self, obs, act, rew, nextObs, done):
        self.obsBuffer[self.ptr] = obs
        self.nextObsBuffer[self.ptr] = nextObs
        self.actBuffer[self.ptr] = act
        self.rewBuffer[self.ptr] = rew
        self.doneBuffer[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batchSize, device=torch.device("cpu")):
        if self.size < batchSize:
            actualBatchSize = self.size
        else:
            actualBatchSize = batchSize

        indices = np.random.choice(self.size, actualBatchSize, replace=False)
        batch = dict(
            obs=self.obsBuffer[indices],
            nextObs=self.nextObsBuffer[indices],
            act=self.actBuffer[indices],
            rew=self.rewBuffer[indices],
            done=self.doneBuffer[indices],
        )

        return {
            key: torch.as_tensor(value, dtype=torch.float32, device=device)
            for key, value in batch.items()
        }

    def __len__(self):
        return self.size
