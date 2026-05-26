"""
Train DQN for the discrete MountainCar-v0 environment.

DQN is suitable here because MountainCar-v0 has a discrete action space:
0 = push left, 1 = no push, 2 = push right.
"""

import argparse
import shutil
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


ENV_ID = "MountainCar-v0"
DEFAULT_TIMESTEPS = 150_000
EVAL_EPISODES = 10
CALLBACK_EVAL_EPISODES = 5
EVAL_FREQ = 5_000
SEED = 42

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "dqn_mountaincar.zip"
FINAL_MODEL_PATH = BASE_DIR / "models" / "dqn_mountaincar_final.zip"
BEST_MODEL_DIR = BASE_DIR / "models" / "dqn_best"
BEST_MODEL_PATH = BEST_MODEL_DIR / "best_model.zip"
LOG_DIR = BASE_DIR / "logs" / "dqn_mountaincar"
EVAL_LOG_DIR = LOG_DIR / "eval"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DQN on Gymnasium MountainCar-v0."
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

    # Important parameters for a small demo:
    # - learning_starts: collect some random experience before learning
    # - exploration_fraction/final_eps: gradually reduce random actions
    # - tensorboard_log: write training curves for TensorBoard
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=1_000,
        exploration_fraction=0.2,
        exploration_final_eps=0.05,
        tensorboard_log=str(LOG_DIR),
        verbose=1,
        seed=SEED,
    )

    print(f"Training DQN for {args.timesteps} timesteps...")
    model.learn(
        total_timesteps=args.timesteps,
        tb_log_name="DQN",
        callback=eval_callback,
    )
    model.save(str(FINAL_MODEL_PATH))

    if BEST_MODEL_PATH.exists():
        shutil.copy2(BEST_MODEL_PATH, MODEL_PATH)
        selected_model = DQN.load(str(MODEL_PATH), env=env)
        print(f"Selected best DQN model from: {BEST_MODEL_PATH}")
    else:
        model.save(str(MODEL_PATH))
        selected_model = model
        print("No callback best model was saved; selected the final DQN model.")

    print(f"Saved selected DQN model to: {MODEL_PATH}")
    print(f"Saved final DQN model to: {FINAL_MODEL_PATH}")

    eval_env = make_env()
    mean_reward, std_reward = evaluate_policy(
        selected_model,
        eval_env,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
        warn=False,
    )
    print(
        f"DQN evaluation over {EVAL_EPISODES} episodes: "
        f"mean_reward={mean_reward:.2f}, std_reward={std_reward:.2f}"
    )

    env.close()
    callback_eval_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
