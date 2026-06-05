"""
Train PPO (tuned) for MountainCarContinuous-v0.

Changes vs original:
1. Reward shaping: bonus for height + velocity towards goal
2. Higher entropy coefficient: prevents policy collapse (std -> 0)
3. Larger network: [256, 256] instead of default [64, 64]
4. More n_steps: better advantage estimation
5. Higher initial log_std: starts with more exploration
6. More timesteps: 300k default instead of 150k
"""

import argparse
import shutil
from pathlib import Path
from typing import SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import RewardWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


ENV_ID = "MountainCarContinuous-v0"
DEFAULT_TIMESTEPS = 300_000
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


class MountainCarRewardShaping(RewardWrapper):
    """Add shaping reward based on height and velocity towards goal.

    Original reward is only given at the goal, making it very sparse.
    This wrapper adds:
    - height bonus: reward proportional to how high the car is
    - velocity bonus: reward when moving right at high position
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._prev_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_pos = obs[0]
        return obs, info

    def reward(self, reward: SupportsFloat) -> SupportsFloat:
        obs = np.array(self.env.unwrapped.state)
        position, velocity = obs[0], obs[1]

        # Height bonus: position ranges from -1.2 to 0.6
        # Normalize so higher position = higher reward
        height_bonus = 10.0 * (np.sin(3 * position) * 0.0025 + 0.5 * velocity * velocity)

        # Progress bonus: reward for moving right when on right side
        progress = 0.0
        if self._prev_pos is not None:
            progress = 5.0 * (position - self._prev_pos) if position > -0.5 else 0.0
        self._prev_pos = position

        return float(reward) + height_bonus + progress


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PPO (tuned) on MountainCarContinuous-v0."
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=DEFAULT_TIMESTEPS,
        help=f"Number of training timesteps. Default: {DEFAULT_TIMESTEPS}",
    )
    parser.add_argument(
        "--no-reward-shaping",
        action="store_true",
        help="Disable reward shaping (use original sparse reward).",
    )
    return parser.parse_args()


def make_env(reward_shaping: bool = True) -> gym.Env:
    """Create env with optional reward shaping."""
    env = gym.make(ENV_ID)
    if reward_shaping:
        env = MountainCarRewardShaping(env)
    env = Monitor(env)
    env.reset(seed=SEED)
    env.action_space.seed(SEED)
    return env


def main() -> None:
    args = parse_args()
    use_shaping = not args.no_reward_shaping

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = make_env(reward_shaping=use_shaping)
    # Eval env uses the SAME setting so best_model selection is consistent
    callback_eval_env = make_env(reward_shaping=use_shaping)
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

    # --- Tuned hyperparameters ---
    # ent_coef=0.01: prevents std from collapsing to 0 (key fix)
    # n_steps=2048: longer rollouts for better advantage estimation
    # n_epochs=20: more passes over each batch
    # policy_kwargs: larger network + higher initial exploration
    policy_kwargs = dict(
        net_arch=[256, 256],
        log_std_init=-1.0,  # initial std ~0.37 (default is 0.0 -> std=1.0 then collapses)
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=20,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,           
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(LOG_DIR),
        verbose=1,
        seed=SEED,
    )

    shaping_status = "ON" if use_shaping else "OFF"
    print(f"Training PPO (tuned) for {args.timesteps} timesteps...")
    print(f"Reward shaping: {shaping_status}")
    print(f"Entropy coef: 0.01 | Network: [256,256] | n_steps: 2048")

    model.learn(
        total_timesteps=args.timesteps,
        tb_log_name="PPO_tuned",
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

    # Evaluate on env WITHOUT reward shaping to see true performance
    eval_env = make_env(reward_shaping=False)
    mean_reward, std_reward = evaluate_policy(
        selected_model,
        eval_env,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
        warn=False,
    )
    print(
        f"PPO (tuned) evaluation over {EVAL_EPISODES} episodes (original reward): "
        f"mean_reward={mean_reward:.2f}, std_reward={std_reward:.2f}"
    )

    env.close()
    callback_eval_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
