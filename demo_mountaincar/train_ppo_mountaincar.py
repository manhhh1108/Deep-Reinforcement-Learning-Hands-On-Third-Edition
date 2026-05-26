"""
Train PPO for the continuous MountainCarContinuous-v0 environment.

PPO is suitable here because MountainCarContinuous-v0 uses a continuous action:
the agent chooses a real-valued push force between -1 and 1.
"""

import argparse
import shutil
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


ENV_ID = "MountainCarContinuous-v0"
DEFAULT_TIMESTEPS = 150_000
EVAL_EPISODES = 10
CALLBACK_EVAL_EPISODES = 5
EVAL_FREQ = 5_000
SEED = 42

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "ppo_mountaincar.zip"
FINAL_MODEL_PATH = BASE_DIR / "models" / "ppo_mountaincar_final.zip"
BEST_MODEL_DIR = BASE_DIR / "models" / "ppo_best"
BEST_MODEL_PATH = BEST_MODEL_DIR / "best_model.zip"
LOG_DIR = BASE_DIR / "logs" / "ppo_mountaincar"
EVAL_LOG_DIR = LOG_DIR / "eval"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PPO on Gymnasium MountainCarContinuous-v0."
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=DEFAULT_TIMESTEPS,
        help=f"Number of training timesteps. Default: {DEFAULT_TIMESTEPS}",
    )
    return parser.parse_args()


def make_env() -> gym.Env:
    """Create the environment and wrap it with Monitor for clean episode logs."""
    env = gym.make(ENV_ID)
    env = Monitor(env)
    env.reset(seed=SEED)
    env.action_space.seed(SEED)
    return env


def main() -> None:
    args = parse_args()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = make_env()
    callback_eval_env = make_env()
    eval_callback = EvalCallback(
        callback_eval_env,
        best_model_save_path=str(BEST_MODEL_DIR),
        log_path=str(EVAL_LOG_DIR),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=CALLBACK_EVAL_EPISODES,
        deterministic=True,
        render=False,
        verbose=1,
    )

    # PPO learns a policy directly. clip_range limits each policy update,
    # helping the training remain stable during continuous control.
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        tensorboard_log=str(LOG_DIR),
        verbose=1,
        seed=SEED,
    )

    print(f"Training PPO for {args.timesteps} timesteps...")
    model.learn(
        total_timesteps=args.timesteps,
        tb_log_name="PPO",
        callback=eval_callback,
    )
    model.save(str(FINAL_MODEL_PATH))

    if BEST_MODEL_PATH.exists():
        shutil.copy2(BEST_MODEL_PATH, MODEL_PATH)
        selected_model = PPO.load(str(MODEL_PATH), env=env)
        print(f"Selected best PPO model from: {BEST_MODEL_PATH}")
    else:
        model.save(str(MODEL_PATH))
        selected_model = model
        print("No callback best model was saved; selected the final PPO model.")

    print(f"Saved selected PPO model to: {MODEL_PATH}")
    print(f"Saved final PPO model to: {FINAL_MODEL_PATH}")

    eval_env = make_env()
    mean_reward, std_reward = evaluate_policy(
        selected_model,
        eval_env,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
        warn=False,
    )
    print(
        f"PPO evaluation over {EVAL_EPISODES} episodes: "
        f"mean_reward={mean_reward:.2f}, std_reward={std_reward:.2f}"
    )

    env.close()
    callback_eval_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
