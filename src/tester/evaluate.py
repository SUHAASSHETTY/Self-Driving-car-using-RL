import argparse
from pathlib import Path
import gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from src.utils.logger import get_logger
from src.utils.config import load_config

logger = get_logger("evaluator")


def make_env(env_name):
    def _init():
        env = gym.make(env_name)
        return Monitor(env)
    return _init


def evaluate(model_path, env_name="CarRacing-v0", episodes=3, render=True):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    # Match EXACT environment used in training
    env = DummyVecEnv([make_env(env_name)])
    env = VecFrameStack(env, n_stack=3)

    logger.info(f"Loaded model from {model_path}")
    model = PPO.load(str(model_path))

    # Open log file (append mode)
    log_file = open("evaluation_logs.txt", "a")

    for ep in range(1, episodes + 1):
        obs = env.reset()
        done = False
        total_reward = 0.0

        # Write episode header
        log_file.write(f"\n================ EPISODE {ep} ================\n")
        print(f"\n================ EPISODE {ep} ================\n")

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            next_obs, reward, done, info = env.step(action)

            # Log message (console + file)
            log_msg = (
                "----- STEP LOG -----\n"
                f"STATE (first 5 values): {obs.flatten()[:5]}\n"
                f"ACTION: {action}\n"
                f"REWARD: {reward[0]}\n"
                "--------------------\n"
            )

            print(log_msg)          # print to terminal
            log_file.write(log_msg) # save to file
            log_file.flush()        # ensure immediate write

            obs = next_obs
            total_reward += reward[0]  # VecEnv returns array

            if render:
                env.render()

        ep_msg = f"Episode {ep}: Reward = {total_reward:.2f}"
        logger.info(ep_msg)

        # Also save episode summary
        log_file.write(ep_msg + "\n")
        log_file.flush()

    log_file.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--no-render", action="store_true")

    args = parser.parse_args()
    cfg = load_config()

    model_path = args.model or f"{cfg['training']['save_dir']}/PPO_CarRacing.zip"

    evaluate(
        model_path,
        env_name=cfg["env"]["name"],
        episodes=args.episodes,
        render=not args.no_render
    )
