'''
# PPO Trainer Implementation
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ----- Policy / Value Networks -----
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.fc(x)

class ValueNet(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.fc(x)


# ----- PPO Update -----
def ppo_update(policy, value, optimizer_policy, optimizer_value,
               states, actions, rewards, old_probs, gamma=0.99, eps_clip=0.2):

    states = torch.FloatTensor(states)
    actions = torch.LongTensor(actions)
    rewards = torch.FloatTensor(rewards)
    old_probs = torch.FloatTensor(old_probs)

    # Compute advantages
    values = value(states).squeeze()
    advantages = rewards - values.detach()

    # Compute new log probabilities
    new_probs = policy(states).gather(1, actions.unsqueeze(1)).squeeze()

    # Ratio
    ratio = new_probs / old_probs

    # Clipped PPO objective
    clip = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip)
    actor_loss = -torch.min(ratio * advantages, clip * advantages).mean()

    # Critic loss
    critic_loss = nn.MSELoss()(values, rewards)

    # Update policy
    optimizer_policy.zero_grad()
    actor_loss.backward()
    optimizer_policy.step()

    # Update value network
    optimizer_value.zero_grad()
    critic_loss.backward()
    optimizer_value.step()
'''

import gym
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
import time

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("trainer")


def make_env(env_id):
    """Create monitored environment."""
    def _init():
        env = gym.make(env_id)
        return Monitor(env)
    return _init


def train(cfg_path="configs/config.yaml"):
    print("TRAINING FUNCTION STARTED (CarRacing PPO)")

    # Load YAML config
    cfg = load_config(cfg_path)

    env_id = cfg["env"]["name"]
    total_timesteps = cfg["training"]["total_timesteps"]
    log_dir = Path(cfg["training"]["log_dir"])
    save_dir = Path(cfg["training"]["save_dir"])

    # Create folders
    log_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Env creation (IMPORTANT: Must match evaluation)
    env = DummyVecEnv([make_env(env_id)])
    env = VecFrameStack(env, n_stack=3)

    # Path of the model
    model_path = save_dir / "PPO_CarRacing.zip"

    # -------------------------------
    # 🚀 LOAD OLD MODEL IF AVAILABLE
    # -------------------------------
    if model_path.exists():
        logger.info("📌 Found existing model. Continuing training...")
        model = PPO.load(str(model_path), env=env)
    else:
        logger.info("🆕 No previous model found. Starting fresh training...")
        model = PPO(
            policy=cfg["training"]["policy"],
            env=env,
            verbose=1,
            tensorboard_log=str(log_dir)
        )

    logger.info(f"Training for {total_timesteps} timesteps")
    logger.info(f"Logs → {log_dir}")
    logger.info(f"Models → {save_dir}")

    # --- ETA CALCULATION SETUP ---
    start_time = time.time()
    last_steps = 0

    def progress_callback(locals_, globals_):
        """
        Called every rollout (2048 steps).
        Shows:
        - Total timesteps so far
        - Steps/sec
        - Estimated time remaining
        """
        nonlocal start_time, last_steps

        current_steps = locals_["self"].num_timesteps
        elapsed = time.time() - start_time

        if elapsed > 0:
            steps_per_sec = current_steps / elapsed
        else:
            steps_per_sec = 0

        remaining_steps = total_timesteps - current_steps
        if steps_per_sec > 0:
            eta_sec = remaining_steps / steps_per_sec
        else:
            eta_sec = 0

        # Format time
        m, s = divmod(int(eta_sec), 60)
        h, m = divmod(m, 60)

        print(f"\n📌 Progress: {current_steps}/{total_timesteps} steps")
        print(f"⚡ Speed: {steps_per_sec:.2f} steps/sec")
        print(f"⏳ ETA: {h:02d}:{m:02d}:{s:02d}\n")

        last_steps = current_steps
        return True

    # -------------------------------
    # 🚀 CONTINUE / START TRAINING
    # -------------------------------
    model.learn(
    total_timesteps=total_timesteps,
    callback=progress_callback)


    # -------------------------------
    # 🚀 SAVE NEW CHECKPOINT
    # -------------------------------
    model.save(str(model_path))
    logger.info(f"Training complete. Model saved at: {model_path}")


if __name__ == "__main__":
    train()
