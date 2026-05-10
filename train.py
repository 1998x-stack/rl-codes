"""Unified Training Script — one command to train any algorithm.

Usage:
    python train.py --algo dqn --env CartPole-v1
    python train.py --algo ppo --env HalfCheetah-v4 --episodes 1000
    python train.py --algo sac --env Humanoid-v5 --lr 1e-3
"""

import argparse
import os
import sys
import warnings

import gymnasium as gym
import numpy as np

warnings.simplefilter("ignore", ResourceWarning)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_core.factory import AgentFactory
from rl_core.logger import TrainingLogger


def parse_args():
    parser = argparse.ArgumentParser(description="Train any RL algorithm")
    parser.add_argument("--algo", required=True, choices=AgentFactory.available(),
                        help="Algorithm name")
    parser.add_argument("--env", required=True,
                        help="Gymnasium environment name")
    parser.add_argument("--episodes", type=int, default=1000,
                        help="Number of training episodes")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max steps per episode")
    parser.add_argument("--render", action="store_true",
                        help="Render environment")
    parser.add_argument("--log-dir", type=str, default="./logs",
                        help="Log directory")
    parser.add_argument("--save-dir", type=str, default="./models",
                        help="Model save directory")
    parser.add_argument("--log-interval", type=int, default=10,
                        help="Print stats every N episodes")
    parser.add_argument("--save-interval", type=int, default=100,
                        help="Save model every N episodes")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--hidden", type=int, nargs="+", default=None,
                        help="Override hidden sizes (e.g. --hidden 256 256)")
    return parser.parse_args()


def _env_action(action):
    """Convert agent action to env-compatible format.
    
    - Discrete actions (int): pass through as-is
    - Continuous actions (array): ensure numpy array
    - Torch tensors: convert to numpy
    """
    # Torch tensor -> numpy
    if hasattr(action, "numpy") and hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    elif hasattr(action, "numpy"):
        action = action.numpy()
    
    # If it's an int (discrete action), keep as-is
    if isinstance(action, (int, np.integer)):
        return int(action)
    
    # If it's a 0-d array or scalar, return as scalar for discrete
    if isinstance(action, np.ndarray) and action.ndim == 0:
        return action.item()
    
    # Otherwise return as numpy array (continuous action)
    if isinstance(action, np.ndarray):
        return action
    
    return action


def main():
    args = parse_args()
    factory = AgentFactory()

    overrides = {}
    if args.lr is not None:
        overrides["learning_rate"] = args.lr
    if args.hidden is not None:
        overrides["hidden_sizes"] = args.hidden

    agent = factory.create(args.algo, args.env, **overrides)

    # Initialize logger (console + file + tensorboard + csv)
    env_name = agent.config.get("env_name", args.env)
    tlog = TrainingLogger(args.algo, env_name, log_dir=args.log_dir)

    print(f"Algorithm: {args.algo} | Env: {env_name}")
    print(f"  Obs: {agent.obs_shape} | Action: {agent.act_shape} ({agent.act_type})")
    print(f"  Device: {agent.device}")
    print(f"  Update: {agent.update_frequency}")
    print(f"  Logs:   {tlog.log_dir}/")
    print(f"  TB:     {tlog.tb_dir}/")
    print(f"  CSV:    {tlog.csv_file}")
    print()

    render_mode = "human" if args.render else None
    env = gym.make(env_name, render_mode=render_mode)

    os.makedirs(args.save_dir, exist_ok=True)
    best_reward = float("-inf")

    for episode in range(1, args.episodes + 1):
        state, _ = env.reset()
        agent.reset()
        episode_reward = 0
        extra_metrics = {}

        for step in range(args.max_steps):
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(_env_action(action))
            done = terminated or truncated

            if agent.update_frequency == "per_step":
                agent.store(state, action, reward, next_state, done)
                metrics = agent.update()
                extra_metrics.update(metrics or {})
            else:
                agent.record_reward(state, action, reward, done)

            state = next_state
            episode_reward += reward

            if done:
                break

        if agent.update_frequency == "per_episode":
            metrics = agent.update()
            extra_metrics.update(metrics or {})

        # Extract loss for logging
        loss = None
        for key in ("loss", "total_loss", "loss_actor", "loss_critic"):
            if key in extra_metrics:
                loss = extra_metrics[key]
                break

        # Clean extra_metrics for logging (keep only scalars)
        log_extra = {k: float(v) for k, v in extra_metrics.items()
                     if isinstance(v, (int, float, np.floating)) and k != loss}

        # Log to console + file + tensorboard + csv
        tlog.log_episode(
            episode=episode,
            reward=episode_reward,
            steps=step + 1,
            loss=loss,
            extra=log_extra,
        )

        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save(os.path.join(args.save_dir, f"{args.algo}_best.pth"))
            tlog.log_checkpoint(episode, f"{args.algo}_best.pth")

        # Periodic save
        if episode % args.save_interval == 0:
            path = os.path.join(args.save_dir, f"{args.algo}_{episode}.pth")
            agent.save(path)
            tlog.log_checkpoint(episode, path)

    env.close()
    tlog.flush()

    # Final summary
    print(f"\n{'=' * 60}")
    print(f"Training complete!")
    print(f"  {tlog.summary}")
    print(f"  Best reward: {best_reward:.1f}")
    print(f"  Models:      {args.save_dir}/")
    print(f"  Logs:        {tlog.log_dir}/")
    print(f"  TensorBoard: tensorboard --logdir {tlog.tb_dir}")
    print(f"{'=' * 60}")

    tlog.close()


if __name__ == "__main__":
    main()
