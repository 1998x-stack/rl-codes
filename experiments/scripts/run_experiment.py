#!/usr/bin/env python3
"""
Experiment Runner — Run algorithm × environment experiments with full error capture.

Usage:
    python experiments/scripts/run_experiment.py --algo dqn --env CartPole-v1 --episodes 200
    python experiments/scripts/run_experiment.py --algo sac --env HalfCheetah-v4 --episodes 100

Output:
    experiments/results/{algo}_{env}/
    ├── experiment.log      ← Full log with stdout/stderr
    ├── metrics.csv         ← Episode-level metrics
    ├── summary.json        ← Experiment summary
    └── tensorboard/        ← TensorBoard events
"""

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime

import gymnasium as gym
import numpy as np

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from rl_core.factory import AgentFactory
from rl_core.logger import TrainingLogger


def run_experiment(algo, env_name, episodes, max_steps, output_dir):
    """Run a single experiment with full error capture."""
    result_dir = os.path.join(output_dir, f"{algo}_{env_name.replace('/', '_')}")
    os.makedirs(result_dir, exist_ok=True)

    log_file = os.path.join(result_dir, "experiment.log")
    summary_file = os.path.join(result_dir, "summary.json")

    # Redirect stdout/stderr to log file
    class Logger:
        def __init__(self, filepath):
            self.terminal = sys.stdout
            self.log = open(filepath, "w")

        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()

        def flush(self):
            self.terminal.flush()
            self.log.flush()

    sys.stdout = Logger(log_file)
    sys.stderr = sys.stdout  # Capture stderr too

    print(f"{'=' * 70}")
    print(f"  Experiment: {algo} on {env_name}")
    print(f"  Started:    {datetime.now().isoformat()}")
    print(f"  Output:     {result_dir}")
    print(f"{'=' * 70}")
    print()

    start_time = time.time()
    experiment_result = {
        "algorithm": algo,
        "environment": env_name,
        "episodes": episodes,
        "max_steps": max_steps,
        "started_at": datetime.now().isoformat(),
        "status": "running",
        "error": None,
    }

    try:
        factory = AgentFactory()
        agent = factory.create(algo, env_name)
        tlog = TrainingLogger(algo, env_name, log_dir=os.path.join(result_dir, "logs"))

        print(f"Algorithm: {algo} | Env: {env_name}")
        print(f"  Obs: {agent.obs_shape} | Action: {agent.act_shape} ({agent.act_type})")
        print(f"  Device: {agent.device}")
        print(f"  Update: {agent.update_frequency}")
        print(f"  Logs:   {tlog.log_dir}/")
        print(f"  CSV:    {tlog.csv_file}")
        print()

        render_mode = None
        env = gym.make(env_name, render_mode=render_mode)

        best_reward = float("-inf")
        errors = []

        for episode in range(1, episodes + 1):
            state, _ = env.reset()
            agent.reset()
            episode_reward = 0
            extra_metrics = {}

            for step in range(max_steps):
                action = agent.act(state)

                # Handle action conversion
                env_action = action
                if hasattr(action, "numpy") and hasattr(action, "detach"):
                    env_action = action.detach().cpu().numpy()
                elif hasattr(action, "numpy"):
                    env_action = action.numpy()
                if isinstance(env_action, (int, np.integer)):
                    env_action = int(env_action)
                elif isinstance(env_action, np.ndarray) and env_action.ndim == 0:
                    env_action = env_action.item()

                next_state, reward, terminated, truncated, _ = env.step(env_action)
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

            log_extra = {k: float(v) for k, v in extra_metrics.items()
                         if isinstance(v, (int, float, np.floating))}

            tlog.log_episode(
                episode=episode,
                reward=episode_reward,
                steps=step + 1,
                loss=loss,
                extra=log_extra,
            )

            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.save(os.path.join(result_dir, "model_best.pth"))
                tlog.log_checkpoint(episode, "model_best.pth")

        env.close()
        tlog.flush()
        tlog.close()

        elapsed = time.time() - start_time
        final_avg = np.mean(tlog.episode_rewards[-100:]) if len(tlog.episode_rewards) >= 100 else np.mean(tlog.episode_rewards)

        experiment_result.update({
            "status": "completed",
            "completed_at": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "total_steps": tlog.total_steps,
            "steps_per_sec": round(tlog.total_steps / max(elapsed, 1e-6), 1),
            "best_reward": round(float(best_reward), 4),
            "final_avg_reward": round(float(final_avg), 4),
            "episodes_completed": tlog.episodes,
        })

        print()
        print(f"{'=' * 70}")
        print(f"  Experiment completed successfully!")
        print(f"  Episodes:     {tlog.episodes}")
        print(f"  Total steps:  {tlog.total_steps}")
        print(f"  Time:         {elapsed:.1f}s")
        print(f"  Steps/sec:    {tlog.total_steps / max(elapsed, 1e-6):.1f}")
        print(f"  Best reward:  {best_reward:.1f}")
        print(f"  Final avg:    {final_avg:.1f}")
        print(f"{'=' * 70}")

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"
        experiment_result.update({
            "status": "failed",
            "error": str(e),
            "error_type": type(e).__name__,
            "completed_at": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
        })

        print()
        print(f"{'=' * 70}")
        print(f"  Experiment FAILED!")
        print(f"  Error: {type(e).__name__}: {e}")
        print(f"  Time:  {elapsed:.1f}s")
        print(f"{'=' * 70}")
        print()
        print(traceback.format_exc())

    finally:
        # Save summary
        with open(summary_file, "w") as f:
            json.dump(experiment_result, f, indent=2, default=str)

        sys.stdout.log.close()
        sys.stdout = sys.stdout.terminal

    return experiment_result


def main():
    parser = argparse.ArgumentParser(description="Run RL experiment")
    parser.add_argument("--algo", required=True, choices=AgentFactory.available(),
                        help="Algorithm name")
    parser.add_argument("--env", required=True,
                        help="Gymnasium environment name")
    parser.add_argument("--episodes", type=int, default=200,
                        help="Number of episodes")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max steps per episode")
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(ROOT, "experiments", "results"),
                        help="Output directory")
    args = parser.parse_args()

    result = run_experiment(args.algo, args.env, args.episodes, args.max_steps, args.output_dir)

    # Exit with error code if failed
    if result["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
