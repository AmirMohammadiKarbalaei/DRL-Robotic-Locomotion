import torch
import matplotlib.pyplot as plt
import os
import numpy as np
import gym

import matplotlib

matplotlib.use("Agg")


def simulate_random_policy(env_name, num_episodes=20, seed=0):
    env = gym.make(env_name)
    random_rewards = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        random_rewards.append(total_reward)
    env.close()
    return random_rewards


def plot_comparison(
    checkpoint_paths,
    labels,
    random_rewards,
    expert_baseline,
    save_filepath,
    ma_window=50,
):
    plt.figure(figsize=(14, 8))
    data = {}

    for path, label in zip(checkpoint_paths, labels):
        if not os.path.exists(path):
            print(f"⚠️ {label} checkpoint not found: {path}")
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        hist = ckpt.get("rewards_history", [])
        if len(hist) >= ma_window:
            data[label] = np.array(hist, dtype=float)

    data["Random Policy"] = np.array(random_rewards, dtype=float)

    for label, vals in data.items():
        if len(vals) < ma_window:
            continue
        ma = np.convolve(vals, np.ones(ma_window) / ma_window, mode="valid")
        episodes = np.arange(ma_window, len(vals) + 1)
        plt.plot(episodes, ma, label=label, linewidth=2)

    plt.axhline(
        expert_baseline,
        color="k",
        linestyle="--",
        label=f"Expert (CleanRL DDPG ≈{expert_baseline})",
    )

    plt.title(f"HalfCheetah-v4: {ma_window}-Episode Moving Average")
    plt.xlabel("Episode")
    plt.ylabel("Smoothed Return")
    plt.grid(linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_filepath, dpi=300)
    plt.close()
    print(f"▶️ Plot saved to {save_filepath}")


if __name__ == "__main__":
    checkpoint_paths = [
        "src/checkpoints/ddpg/ddpgfinal_model.pth",
        "src/checkpoints/td3/td3final_model",
        "src/checkpoints/sac/sacfinal_model.pt",
        "src/checkpoints/tqc/tqcfinal_model.pt",
    ]
    labels = ["DDPG", "TD3", "SAC", "TQC"]

    random_rewards = simulate_random_policy("HalfCheetah-v4", num_episodes=1000)
    expert_baseline = 10000

    plot_comparison(
        checkpoint_paths,
        labels,
        random_rewards,
        expert_baseline,
        save_filepath="comparison_plot.png",
        ma_window=50,
    )
