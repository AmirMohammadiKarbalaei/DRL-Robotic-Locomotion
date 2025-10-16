import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime
from pathlib import Path
import os
import argparse
import json
import cv2

# from src.DDPG import DDPG
from src.TD3 import TD3
from src.DDPG import DDPG
from src.SAC import SAC
from src.TQC import TQC


MODEL_PATHS = {
    "sac": "src/checkpoints/sac/sacfinal_model.pt",
    "tqc": "src/checkpoints/tqc/tqcfinal_model.pt",
    "ddpg": "src/checkpoints/ddpg/ddpgfinal_model.pth",
    "td3": "src/checkpoints/td3/td3final_model",
}


def evaluate_agent(agent_type: str):

    model_path = MODEL_PATHS[agent_type.lower()]
    if not os.path.exists(model_path):
        print(
            f"\nModel file not found at {model_path}. Please ensure the model is saved at the expected location or change MODEL_PATHS."
        )
        return None, [], None

    num_episodes = 20
    record_best_worst = True

    print(f"Evaluating model: {model_path}")
    print(f"Agent type:      {agent_type}")
    base_dir = Path("evaluation_results")
    agent_dir = base_dir / agent_type.lower()
    agent_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("HalfCheetah-v4", render_mode="rgb_array")

    if agent_type.lower() == "sac":
        agent = SAC.load_from_filepath(model_path)
    elif agent_type.lower() == "tqc":
        agent = TQC.load_from_filepath(model_path)
    elif agent_type.lower() == "td3":

        agent = TD3(
            num_state_dims=env.observation_space.shape[0],
            num_action_dims=env.action_space.shape[0],
            max_action=env.action_space.high[0],
            actor_learning_rate=3e-4,
            critic_learning_rate=3e-4,
            discount_factor=0.99,
            soft_update_rate=0.005,
            buffer_size=1_000_000,
            batch_size=256,
            noise_std=0.2,
            use_OAI_warmup=False,
            warmup_steps=25000,
            policy_delay=2,
            target_policy_noise=0.1,
            noise_type="ou",
            target_noise_clip=0.2,
            seed=42,
        )

        # lab computers compatiability
        def safe_load_model(self, filepath):
            checkpoint = torch.load(
                filepath, map_location=self.device, weights_only=False
            )
            self.actor.load_state_dict(checkpoint["actor_state_dict"])
            self.actor_target.load_state_dict(checkpoint["actor_target_state_dict"])
            self.critic.load_state_dict(checkpoint["critic_state_dict"])
            self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
            self.actor_optimizer.load_state_dict(
                checkpoint["actor_optimizer_state_dict"]
            )
            self.critic_optimizer.load_state_dict(
                checkpoint["critic_optimizer_state_dict"]
            )
            if "critic2_state_dict" in checkpoint:  # TD3 double-critic
                self.critic2.load_state_dict(checkpoint["critic2_state_dict"])
                self.critic2_target.load_state_dict(
                    checkpoint["critic2_target_state_dict"]
                )
                self.critic2_optimizer.load_state_dict(
                    checkpoint["critic2_optimizer_state_dict"]
                )
            return self

        import types

        agent.load_model = types.MethodType(safe_load_model, agent)
        agent.load_model(model_path)

    elif agent_type.lower() == "ddpg":
        agent = DDPG(
            num_state_dims=env.observation_space.shape[0],
            num_action_dims=env.action_space.shape[0],
            max_action=env.action_space.high[0],
            actor_learning_rate=3e-4,
            critic_learning_rate=3e-4,
            discount_factor=0.99,
            soft_update_rate=0.005,
            buffer_size=1_000_000,
            batch_size=256,
            noise_std=0.1,
            use_OAI_warmup=False,
            warmup_steps=25000,
            seed=42,
        )
        agent.load_model(model_path)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
    rewards, episode_lengths, all_actions = [], [], []
    best_reward, worst_reward = float("-inf"), float("inf")
    best_episode, worst_episode = None, None
    sample_episode_frames = None
    for ep in range(num_episodes):
        state, _ = env.reset()
        ep_reward = 0
        ep_actions = []
        frames = []

        while True:
            frames.append(env.render())

            # deterministic actions during evaluation
            if agent_type.lower() in ("ddpg", "td3"):
                action = agent.select_action(state, noise=False)
            else:
                action = agent.select_action(state, deterministic=True)

            ep_actions.append(action)

            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward

            if terminated or truncated:
                break

        rewards.append(ep_reward)
        episode_lengths.append(len(ep_actions))
        all_actions.extend(ep_actions)

        if ep_reward > best_reward:
            best_reward, best_episode = ep_reward, (
                frames if record_best_worst else None
            )
        if ep_reward < worst_reward:
            worst_reward, worst_episode = ep_reward, (
                frames if record_best_worst else None
            )
        if ep == num_episodes // 2:
            sample_episode_frames = frames

        print(f"Episode {ep+1:02}/{num_episodes}: reward = {ep_reward:.2f}")

    rewards_np = np.asarray(rewards, dtype=float)
    mean_reward = rewards_np.mean()
    std_reward = rewards_np.std()
    max_reward = rewards_np.max()
    min_reward = rewards_np.min()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = Path(model_path).name
    result_prefix = f"{model_name}_{timestamp}"

    plt.figure(figsize=(10, 6))
    sns.histplot(rewards_np, kde=True)
    plt.title(f"{agent_type.upper()} reward distribution ({num_episodes} episodes)")
    plt.xlabel("Episode reward")
    plt.ylabel("Count")
    plt.savefig(agent_dir / f"{result_prefix}_reward_distribution.png")
    plt.close()
    plt.figure(figsize=(10, 6))
    pd.DataFrame(all_actions).boxplot()
    plt.title(f"{agent_type.upper()} action distribution by dimension")
    plt.xlabel("Action dimension")
    plt.ylabel("Action value")
    plt.savefig(agent_dir / f"{result_prefix}_action_distribution.png")
    plt.close()

    if record_best_worst and best_episode and worst_episode:
        save_video(best_episode, agent_dir / f"{result_prefix}_best_episode.mp4")
        save_video(worst_episode, agent_dir / f"{result_prefix}_worst_episode.mp4")

    results = {
        "agent_type": agent_type,
        "model_path": model_path,
        "num_episodes": num_episodes,
        "mean_reward": float(mean_reward),
        "std_reward": float(std_reward),
        "max_reward": float(max_reward),
        "min_reward": float(min_reward),
        "rewards": [float(r) for r in rewards],
        "episode_lengths": [int(l) for l in episode_lengths],
        "timestamp": timestamp,
    }
    with open(agent_dir / f"{result_prefix}_results.json", "w") as fp:
        json.dump(results, fp, indent=4)

    env.close()
    return results, rewards, sample_episode_frames


def save_video(frames, filename):

    h, w, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(filename), fourcc, 30.0, (w, h))
    for fr in frames:
        out.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    out.release()


def create_combined_video(agent_frames, output_filename):

    if not agent_frames:
        print("No frames found – skipping combined video.")
        return

    valid_agents = [a for a, f in agent_frames.items() if f]
    if not valid_agents:
        print("No valid frames – skipping combined video.")
        return

    sample_agent = valid_agents[0]
    fh, fw, _ = agent_frames[sample_agent][0].shape

    label_h = 60
    grid_h = fh * 2 + label_h * 2
    grid_w = fw * 2
    font = cv2.FONT_HERSHEY_SIMPLEX

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_filename, fourcc, 30.0, (grid_w, grid_h))

    n_frames = min(len(agent_frames[a]) for a in valid_agents)
    print(f"Creating combined video with agents: {', '.join(valid_agents)}")

    for idx in range(n_frames):
        grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        for i, ag in enumerate(valid_agents[:4]):  # max 4 agents
            px = (i % 2) * fw
            py = (i // 2) * (fh + label_h)
            frame = agent_frames[ag][idx]
            grid[py : py + fh, px : px + fw] = frame

            # label background & text
            cv2.rectangle(
                grid, (px, py + fh + 10), (px + 150, py + fh + 50), (50, 50, 50), -1
            )
            cv2.putText(
                grid, ag.upper(), (px + 10, py + fh + 40), font, 1.2, (255, 255, 255), 2
            )
        out.write(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    out.release()
    print(f"Combined video saved to {output_filename}")


def plot_combined_rewards(agent_rewards: dict, timestamp: str):

    if not agent_rewards:
        return
    plt.figure(figsize=(12, 8))
    for ag, rs in agent_rewards.items():
        plt.plot(rs, label=ag.upper())
    plt.title("Episode rewards comparison")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(True)
    out = Path("evaluation_results") / f"combined_rewards_{timestamp}.png"
    plt.savefig(out)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL agents")
    parser.add_argument(
        "--agent",
        nargs="+",
        choices=["sac", "tqc", "ddpg", "td3"],
        default=["sac", "tqc", "ddpg", "td3"],
        help="Agent types to evaluate",
    )
    args = parser.parse_args()

    ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_rewards = {}
    all_sample_frames = {}

    for ag in args.agent:
        res, rs, frames = evaluate_agent(ag)
        if rs:  # skip if evaluation failed
            all_rewards[ag] = rs
            all_sample_frames[ag] = frames

    base_dir = Path("evaluation_results")
    if all_sample_frames:
        combined_vid = base_dir / f"combined_agent_comparison_{ts_now}.mp4"
        create_combined_video(all_sample_frames, str(combined_vid))
    plot_combined_rewards(all_rewards, ts_now)

    print(
        "\nAll evaluations complete. Results are in evaluation_results/<agent>/ sub-folders."
    )
