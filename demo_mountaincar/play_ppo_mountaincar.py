"""
Play a trained PPO model on MountainCarContinuous-v0 with human rendering.

Run train_ppo_mountaincar.py first so models/ppo_mountaincar.zip exists.
"""

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO


ENV_ID = "MountainCarContinuous-v0"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "ppo_mountaincar.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a trained PPO agent on MountainCarContinuous-v0."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="Number of episodes to play. Use 0 for endless play. Default: 0",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run train_ppo_mountaincar.py first."
        )

    env = gym.make(ENV_ID, render_mode="human")
    model = PPO.load(str(MODEL_PATH))

    episode = 0
    try:
        while args.episodes == 0 or episode < args.episodes:
            obs, _ = env.reset()
            terminated = False
            truncated = False
            total_reward = 0.0
            steps = 0

            while not terminated and not truncated:
                # MountainCarContinuous-v0 expects a continuous action array.
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                steps += 1

            episode += 1
            print(
                f"Episode {episode}: reward={total_reward:.2f}, steps={steps}"
            )
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
