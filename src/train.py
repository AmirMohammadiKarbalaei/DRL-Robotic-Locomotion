# ------------------------
# Use this file to train the model, by running:
# python train.py --agent {sac|tqc|ddpg|td3} --parallel
# ------------------------
#One major change is that budget(training steps) is used to 
import os
import json
import time
import argparse
import multiprocessing as mp
from typing import List
from datetime import datetime
import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
from tqdm import tqdm

from replay_buffer import ReplayBuffer
from SAC import SAC
from TQC import TQC
from DDPG import DDPG
from TD3 import TD3


TRAIN_STEPS = 1_000_000
# TRAIN_STEPS = 400_000
maxStepsForHalfCheetah = 1000  #half cheetah dault
checkpointRoot = "./checkpoints"
os.makedirs(checkpointRoot, exist_ok=True)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")



def getTimesstamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


#individual reward plot
def savePlot(arr: np.ndarray, title: str, path: str, smooth=True):
    plt.figure(figsize=(6, 3))
    if smooth and len(arr) > 10:
        win = max(1, len(arr) // 200)
        arr = np.convolve(arr, np.ones(win) / win, mode="valid")
    plt.plot(arr)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# this is for meta.json to track the training time and memory usage
def metaRecord(folder: str, t0: float, t1: float):
    peak = torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else 0
    json.dump(
        dict(
            wall_time_s=t1 - t0,
            peak_cuda_mem_mb=int(peak),
            start_iso=time.strftime("%F %T", time.localtime(t0)),
            end_iso=time.strftime("%F %T", time.localtime(t1)),
        ),
        open(os.path.join(folder, "meta.json"), "w"),
        indent=2,
    )


#ive used same hyperparams that gave me approx 10k reward at end of 1 mil training steps
def train_ddpg(budget: int, seed: int):
    timestamp = getTimesstamp()
    out = f"{checkpointRoot}/ddpg_{timestamp}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    env = gym.make("HalfCheetah-v4")
    agent = DDPG(
        env.observation_space.shape[0],
        env.action_space.shape[0],
        env.action_space.high[0],
        seed=seed,
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        discount_factor=0.99,
        soft_update_rate=0.005,
        buffer_size=1_000_000,
        batch_size=256,
        noise_std=0.1,
        use_OAI_warmup=False,
        warmup_steps=25000,
    )

    rewards, steps = [], 0
    ep = 0
    while steps < budget:
        s, _ = env.reset(seed=seed + ep)
        ep_ret = 0
        done = trunc = False
        while not (done or trunc) and steps < budget:
            agent.state_norm.update(s.reshape(1, -1))
            a = agent.select_action(s)
            ns, r, done, trunc, info = env.step(a)
            agent.store_transition(
                s, a, r, ns, done and not info.get("TimeLimit.truncated", False)
            )
            if steps >= agent.warmup_steps:
                agent.train_step()
            s = ns
            ep_ret += r
            steps += 1
        rewards.append(ep_ret)
        print(f"[DDPG] Ep {ep:4d} | Return {ep_ret:8.2f} | Steps {steps}/{budget}")
        ep += 1

    np.save(f"{out}/rewards.npy", np.array(rewards))
    agent.save_model(f"{out}/final_model.pth", rewards_history=rewards)
    savePlot(np.array(rewards), "DDPG reward", f"{out}/performance.png", False)
    metaRecord(out, t0, time.time())


def train_td3(budget: int, seed: int):
    timestamp = getTimesstamp()
    out = f"{checkpointRoot}/td3_{timestamp}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    env = gym.make("HalfCheetah-v5")

    # ive matched the hyperparams from DDPG_testing.ipynb
    agent = TD3(
        num_state_dims=env.observation_space.shape[0],
        num_action_dims=env.action_space.shape[0],
        max_action=env.action_space.high[0],
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        discount_factor=0.99,
        soft_update_rate=5e-4,
        buffer_size=1_000_000,
        batch_size=256,
        noise_type="ou",
        noise_std=0.2,
        use_OAI_warmup=True, #td3 had this as true, but i didnt use it for DDPG training
        warmup_steps=25000,
        policy_delay=2,
        target_policy_noise=0.1,
        target_noise_clip=0.2,
    )

    # Ensure agent has these attributes if used below
    if not hasattr(agent, 'replay_buffer') or not hasattr(agent.replay_buffer, 'size'):
         raise AttributeError("Agent must have a 'replay_buffer' attribute with a 'size' property for this training loop.")
    if not hasattr(agent, 'batch_size'):
         raise AttributeError("Agent must have a 'batch_size' attribute.")


    rewards, steps, ep = [], 0, 0
    print(f"[TD3 ] Starting training loop with budget: {budget} steps.")
    print(f"[TD3 ] Agent warmup_steps parameter set to: {agent.warmup_steps}")
    print(f"[TD3 ] Training will start when replay buffer size >= {agent.batch_size}")

    while steps < budget:
        s, _ = env.reset(seed=seed + ep)
        ep_ret = 0
        ep_steps = 0

        for _ in range(maxStepsForHalfCheetah):
            a = agent.select_action(s)
            ns, r, done, trunc, _ = env.step(a)

            agent.store_transition(s, a, r, ns, done or trunc)

            # used previous loic to train as soon as buffer has enough samples for a batch
            if agent.replay_buffer.size >= agent.batch_size:
                 agent.train_step()
            # else: 
            #     if steps % 100 == 0: print(f"Step {steps}: Buffer size {agent.replay_buffer.size}/{agent.batch_size}, not training yet.")

            s = ns
            ep_ret += r
            steps += 1
            ep_steps += 1

            
            if done or trunc or steps >= budget:
                break


        rewards.append(ep_ret)
        if hasattr(agent, 'rewards_history') and isinstance(agent.rewards_history, list):
            agent.rewards_history.append(ep_ret)

        print(f"[TD3 ] Ep {ep:4d} | Return {ep_ret:8.2f} | Ep Steps: {ep_steps:4d} | Total Steps {steps}/{budget}")
        ep += 1

    np.save(f"{out}/rewards.npy", np.array(rewards))
    save_path = f"{out}/final_model.pth"
    if hasattr(agent, 'save_model'):
        agent.save_model(save_path)
        print(f"Saved final model to {save_path}")
    elif hasattr(agent, 'save'):
         agent.save(save_path)
         print(f"Saved final model to {save_path}")
    else:
        print("Warning: Agent does not have a 'save_model' or 'save' method.")

    savePlot(np.array(rewards), "TD3 reward (Replicated)", f"{out}/performance.png", True)
    metaRecord(out, t0, time.time())

    print(f"Training finished. Results saved in {out}")




# THIS IS THE SAME AS THE ORGIINAL TRAIN.PY FILE AND WORKS PERFECTLY. PLEASE DO NOT CHANGE SAC AND TQC
def train_sac_tqc(name: str, budget: int, seed: int):
    timestamp = getTimesstamp()
    out = f"{checkpointRoot}/{name}_{timestamp}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    env = gym.make("HalfCheetah-v4")
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    act_lim = env.action_space.high[0]
    if name == "sac":
        agent = SAC(
            obsDim=od, 
            actDim=ad, 
            actLimit=act_lim, 
            hiddenDim=256, 
            policyLr=3e-4, 
            qLr=3e-4, 
            alphaLr=3e-4, 
            gamma=0.99, 
            tau=0.005, 
            alpha=0.2, 
            autoEntropyTuning=True, 
            targetEntropy=None
        )
    else:
        agent = TQC(
            obs_dim=od, 
            act_dim=ad, 
            act_limit=act_lim, 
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
            top_quantiles_to_drop=2
        )

    rb = ReplayBuffer(int(1e6), od, ad)
    random = budget // 8
    rewards, steps, ep_ret, ep = [], 0, 0, 0
    s, _ = env.reset(seed=seed)
    pbar = tqdm(total=budget, desc=f"{name.upper()} ts", mininterval=10)
    while steps < budget:
        a = env.action_space.sample() if steps < random else agent.select_action(s)
        ns, r, term, trunc, _ = env.step(a)
        rb.push(s, a, r, ns, float(term))
        if steps >= random and len(rb) >= 256:
            agent.update(rb.sample(256, device=device))
        ep_ret += r
        steps += 1
        pbar.update(1)
        if term or trunc:
            rewards.append(ep_ret)
            print(
                f"[{name.upper():3s}] Ep {ep:4d} | Return {ep_ret:8.2f} | Steps {steps}/{budget}"
            )
            ep += 1
            ep_ret = 0
            s, _ = env.reset()
        else:
            s = ns
    pbar.close()

    np.save(f"{out}/rewards.npy", np.array(rewards))
    agent.save(f"{out}/final_model.pt", rewards_history=rewards)
    savePlot(
        np.array(rewards), f"{name.upper()} reward", f"{out}/performance.png", True
    )
    metaRecord(out, t0, time.time())


#map
DISPATCH = {
    "ddpg": train_ddpg,
    "td3": train_td3,
    "sac": lambda b, s: train_sac_tqc("sac", b, s),
    "tqc": lambda b, s: train_sac_tqc("tqc", b, s),
}

#for parallel training
def worker(name: str, budget: int, seed: int):
    DISPATCH[name](budget, seed)



def combinedPlot(agent_list: List[str], budget: int):
    timestamp = getTimesstamp()
    plt.figure(figsize=(10, 6))
    agent_dirs = {}

    # Find the latest directory for each agent
    for a in agent_list:
        dirs = [d for d in os.listdir(checkpointRoot) if d.startswith(a + "_")]
        if not dirs:
            continue
        # Sort by timestamp (newest first)
        latest_dir = sorted(dirs, reverse=True)[0]
        agent_dirs[a] = latest_dir

    for a in agent_list:
        if a not in agent_dirs:
            continue
        p = f"{checkpointRoot}/{agent_dirs[a]}/rewards.npy"
        if not os.path.exists(p):
            continue
        r = np.load(p)
        win = max(1, len(r) // 200)
        sm = np.convolve(r, np.ones(win) / win, mode="valid")
        x = np.arange(len(sm)) * maxStepsForHalfCheetah
        plt.plot(x, sm, label=a.upper())
    plt.title(f"All agents – {budget:,} env-steps each")
    plt.xlabel("Environment steps")
    plt.ylabel("Reward (smoothed)")
    plt.grid(True, ls="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{checkpointRoot}/all_agents_performance_{timestamp}.png")
    plt.close()



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=["sac"], choices=list(DISPATCH))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()

    B = args.steps if args.steps else TRAIN_STEPS
    if args.parallel and len(args.agents) > 1:
        mp.set_start_method("spawn", force=True)
        procs = [mp.Process(target=worker, args=(a, B, args.seed)) for a in args.agents]
        [p.start() for p in procs]
        [p.join() for p in procs]
    else:
        for a in args.agents:
            worker(a, B, args.seed)

    combinedPlot(args.agents, B)
