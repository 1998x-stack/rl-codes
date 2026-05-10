"""RL Codes CLI — Unified training command.

Usage:
    rl-train --algo ppo --env CartPole-v1 --episodes 1000
"""

import argparse
import os
import warnings

import gymnasium as gym
import numpy as np

from rl_codes import AgentFactory
from rl_codes.core.logger import TrainingLogger

warnings.simplefilter("ignore", ResourceWarning)


def _env_action(action):
    """Convert agent action to env-compatible format."""
    if hasattr(action, "numpy") and hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    elif hasattr(action, "numpy"):
        action = action.numpy()
    if isinstance(action, (int, np.integer)):
        return int(action)
    if isinstance(action, np.ndarray) and action.ndim == 0:
        return action.item()
    return action


def main():
    """Main entry point for rl-train CLI."""
    parser = argparse.ArgumentParser(description="Train any RL algorithm", prog="rl-train")
    parser.add_argument("--algo", required=True, choices=AgentFactory.available())
    parser.add_argument("--env", required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--log-dir", type=str, default="./logs")
    parser.add_argument("--save-dir", type=str, default="./models")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden", type=int, nargs="+", default=None)
    args = parser.parse_args()

    factory = AgentFactory()
    overrides = {}
    if args.lr is not None:
        overrides["learning_rate"] = args.lr
    if args.hidden is not None:
        overrides["hidden_sizes"] = args.hidden

    agent = factory.create(args.algo, args.env, **overrides)
    env_name = agent.config.get("env_name", args.env)
    tlog = TrainingLogger(args.algo, env_name, log_dir=args.log_dir)

    print(f"Algorithm: {args.algo} | Env: {env_name}")
    print(f"  Obs: {agent.obs_shape} | Action: {agent.act_shape} ({agent.act_type})")
    print(f"  Device: {agent.device}")
    print(f"  Logs:   {tlog.log_dir}/")
    print()

    env = gym.make(env_name, render_mode="human" if args.render else None)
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
                if metrics:
                    extra_metrics.update(metrics)
            else:
                agent.record_reward(state, action, reward, done)

            state = next_state
            episode_reward += reward

            if done:
                break

        if agent.update_frequency == "per_episode":
            metrics = agent.update()
            if metrics:
                extra_metrics.update(metrics)

        loss = None
        for key in ("loss", "total_loss", "loss_actor", "loss_critic"):
            if key in extra_metrics:
                loss = extra_metrics[key]
                break

        log_extra = {
            k: float(v)
            for k, v in extra_metrics.items()
            if isinstance(v, (int, float, np.floating))
        }

        tlog.log_episode(
            episode=episode,
            reward=episode_reward,
            steps=step + 1,
            loss=loss,
            extra=log_extra,
        )

        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save(os.path.join(args.save_dir, f"{args.algo}_best.pth"))

        if episode % args.save_interval == 0:
            agent.save(os.path.join(args.save_dir, f"{args.algo}_{episode}.pth"))

    env.close()
    tlog.flush()
    tlog.close()

    print(f"\n{'=' * 60}")
    print("Training complete!")
    print(f"  {tlog.summary}")
    print(f"  Best reward: {best_reward:.1f}")
    print(f"  TensorBoard: tensorboard --logdir {tlog.tb_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
