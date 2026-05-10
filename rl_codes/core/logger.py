"""Unified Logger — structured logging + TensorBoard metrics for all algorithms."""

import os
import time
from datetime import datetime
from typing import Optional, Dict, Any

import numpy as np

try:
    from tensorboardX import SummaryWriter
except ImportError:
    SummaryWriter = None  # type: ignore

try:
    from loguru import logger
except ImportError:
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


class TrainingLogger:
    """
    Unified logger that writes to:
    1. Console + file (loguru)
    2. TensorBoard (SummaryWriter)
    3. CSV file (for post-hoc analysis)

    Usage:
        log = TrainingLogger("ppo", "Pendulum-v1")
        log.log_episode(1, reward=150.0, loss=0.42, steps=200)
        log.flush()
        log.close()
    """

    def __init__(
        self,
        algorithm: str,
        env_name: str,
        log_dir: str = "./logs",
        tb_dir: str = None,
    ):
        self.algorithm = algorithm
        self.env_name = env_name
        self.log_dir = os.path.join(log_dir, algorithm, env_name.replace("/", "_"))
        self.tb_dir = tb_dir or os.path.join(self.log_dir, "tensorboard")

        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.tb_dir, exist_ok=True)

        # File logger
        self.log_file = os.path.join(self.log_dir, "train.log")
        self.logger_id = logger.add(
            self.log_file,
            rotation="10 MB",
            retention="30 days",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        )

        # TensorBoard writer
        self.tb_writer: Optional[Any] = None
        if SummaryWriter is not None:
            self.tb_writer = SummaryWriter(self.tb_dir)
            # Log experiment metadata
            self.tb_writer.add_text("config/algorithm", algorithm)
            self.tb_writer.add_text("config/environment", env_name)
            self.tb_writer.add_text("config/timestamp", datetime.now().isoformat())

        # CSV file
        self.csv_file = os.path.join(self.log_dir, "metrics.csv")
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, "w") as f:
                f.write("episode,reward,steps,loss,mean_100,mean_500,best,steps_per_sec\n")

        # Episode tracking
        self.episodes = 0
        self.total_steps = 0
        self.episode_rewards: list = []
        self.episode_lengths: list = []
        self.start_time = time.time()

    def log_episode(
        self,
        episode: int,
        reward: float,
        steps: int,
        loss: Optional[float] = None,
        extra: Optional[Dict[str, float]] = None,
        window: int = 100,
    ) -> Dict[str, float]:
        """
        Log a completed episode.

        Args:
            episode: episode number (1-indexed)
            reward: total episode reward
            steps: number of steps in this episode
            loss: latest training loss (if any)
            extra: additional scalar metrics (e.g., epsilon, alpha, entropy)
            window: moving average window size
        """
        self.episodes = episode
        self.total_steps += steps
        self.episode_rewards.append(reward)
        self.episode_lengths.append(steps)

        elapsed = time.time() - self.start_time
        sps = self.total_steps / max(elapsed, 1e-6)

        # Moving averages
        ma_10 = np.mean(self.episode_rewards[-min(10, len(self.episode_rewards)) :])
        ma_w = np.mean(self.episode_rewards[-min(window, len(self.episode_rewards)) :])
        best = max(self.episode_rewards)

        # Build log message
        parts = [
            f"Ep {episode:6d}",
            f"Reward: {reward:8.1f}",
            f"Avg({window}): {ma_w:7.1f}",
            f"Best: {best:6.1f}",
            f"Steps: {steps:4d}",
        ]
        if loss is not None:
            parts.append(f"Loss: {loss:.4f}")
        if extra:
            for k, v in extra.items():
                parts.append(f"{k}: {v:.4f}")

        msg = " | ".join(parts)
        logger.info(msg)

        # TensorBoard scalars
        if self.tb_writer:
            self.tb_writer.add_scalar("reward/episode", reward, episode)
            self.tb_writer.add_scalar(f"reward/ma_{window}", ma_w, episode)
            self.tb_writer.add_scalar("reward/best", best, episode)
            self.tb_writer.add_scalar("reward/ma_10", ma_10, episode)
            self.tb_writer.add_scalar("episode/length", steps, episode)
            self.tb_writer.add_scalar("episode/steps_per_sec", sps, episode)

            if loss is not None:
                self.tb_writer.add_scalar("loss/train", loss, episode)

            if extra:
                for k, v in extra.items():
                    self.tb_writer.add_scalar(f"misc/{k}", v, episode)

        # CSV
        with open(self.csv_file, "a") as f:
            f.write(
                f"{episode},{reward:.6f},{steps},{loss or 0:.6f},{ma_w:.6f},{ma_10:.6f},{best:.6f},{sps:.1f}\n"
            )

        return {"reward": reward, "ma": ma_w, "best": best, "loss": loss}

    def log_error(self, episode: int, error: Exception) -> None:
        """Log an error during training."""
        logger.error(f"Episode {episode}: {type(error).__name__}: {error}")
        if self.tb_writer:
            self.tb_writer.add_text("errors/latest", f"{type(error).__name__}: {error}", episode)

    def log_checkpoint(self, episode: int, path: str) -> None:
        """Log a model checkpoint save."""
        logger.info(f"Checkpoint saved: {path} (episode {episode})")

    def flush(self) -> None:
        """Flush TensorBoard writer."""
        if self.tb_writer:
            self.tb_writer.flush()

    def close(self) -> None:
        """Close all loggers."""
        if self.tb_writer:
            self.tb_writer.close()
        logger.remove(self.logger_id)
        logger.info(f"Training complete: {self.episodes} episodes, {self.total_steps} total steps")

    @property
    def summary(self) -> str:
        """Training summary string."""
        elapsed = time.time() - self.start_time
        if not self.episode_rewards:
            return "No episodes completed"
        return (
            f"Episodes: {self.episodes} | "
            f"Total steps: {self.total_steps} | "
            f"Time: {elapsed:.1f}s | "
            f"Steps/sec: {self.total_steps / max(elapsed, 1e-6):.1f} | "
            f"Final avg(100): {np.mean(self.episode_rewards[-100:]):.1f} | "
            f"Best: {max(self.episode_rewards):.1f}"
        )
