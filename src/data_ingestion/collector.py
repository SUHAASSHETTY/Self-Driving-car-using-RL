import gym
import numpy as np
from pathlib import Path

def collect_random_episodes(env_name="CarRacing-v0", episodes=2, out_dir="data/raw"):
    """
    Collects random gameplay episodes. Useful for debugging data pipeline.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    env = gym.make(env_name)

    for ep in range(episodes):
        obs = env.reset()
        done = False
        frames = []
        total_reward = 0.0

        while not done:
            action = env.action_space.sample()
            obs, reward, done, info = env.step(action)
            total_reward += reward
            frames.append(obs)

        file_path = f"{out_dir}/episode_{ep}.npz"
        np.savez_compressed(file_path, frames=np.array(frames), reward=total_reward)

        print(f"[DATA] Saved episode {ep} → {file_path} (Reward: {total_reward:.2f})")

    env.close()


if __name__ == "__main__":
    collect_random_episodes()
