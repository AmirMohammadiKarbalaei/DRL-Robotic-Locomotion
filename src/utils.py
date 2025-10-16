import imageio
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import gymnasium as gym

def plotRewards(timesteps, rewardsHistory, filename="performance.png", agentType=""):
    plt.figure(1)
    plt.clf()
    plt.plot(timesteps, rewardsHistory, label="avg eval return")
    plt.xlabel("timesteps")
    plt.ylabel("average episode return")
    plt.title(f"{agentType} training performance")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.pause(0.01)

def recordVideo(envName, agent, videoLength=1000, filename="rl_video.mp4", seed=None):
    print(f"recording to {filename}...")
    recordEnv = gym.make(envName, render_mode="rgb_array")
    frames = []

    obs, _ = recordEnv.reset(seed=seed)

    for _ in tqdm(range(videoLength), desc="Recording Frames"):
        frame = recordEnv.render()
        if frame is None:
            print("warning in record video")
            recordEnv.close()
            return
        frames.append(frame)
        action = agent.select_action(obs, deterministic=True)
        obs, _, terminated, truncated, _ = recordEnv.step(action)
        if terminated or truncated:
            obs, _ = recordEnv.reset()

    recordEnv.close()

    if frames:
        fps = recordEnv.metadata.get("render_fps", 30)
        try:
            imageio.mimsave(filename, frames, fps=fps)
            print(f"video saved {filename}")
        except Exception as e:
            print(f"error saving video: {e}")
    else:
        print("warning: video not saved.")
