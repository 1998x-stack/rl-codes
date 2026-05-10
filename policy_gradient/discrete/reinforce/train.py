"""
REINFORCE 训练脚本
"""

import gymnasium as gym
import os
import numpy as np
from loguru import logger
from reinforce_agent import ReinforceAgent
from config import (
    ENV_NAME, SEED, MAX_EPISODES, MAX_STEPS,
    LOG_INTERVAL, SAVE_INTERVAL, LOG_DIR, MODEL_DIR
)


def train():
    # 创建环境
    env = gym.make(ENV_NAME)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    logger.info(f"Environment: {ENV_NAME}")
    logger.info(f"State dim: {state_dim}, Action dim: {action_dim}")
    logger.info(f"Device: {'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu'}")

    # 创建智能体
    agent = ReinforceAgent(state_dim, action_dim)

    # 创建日志和模型目录
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    logger.add(os.path.join(LOG_DIR, "train.log"), rotation="10 MB")

    rewards_history = []

    for episode in range(MAX_EPISODES):
        state, _ = env.reset()
        episode_reward = 0.0

        for step in range(MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_reward(reward)
            episode_reward += reward
            state = next_state

            if done:
                break

        # Episode 结束，更新策略
        loss = agent.update()
        rewards_history.append(episode_reward)

        # 打印日志
        if (episode + 1) % LOG_INTERVAL == 0:
            recent = np.mean(rewards_history[-LOG_INTERVAL:])
            logger.info(
                f"Episode {episode + 1:5d} | "
                f"Reward: {episode_reward:6.1f} | "
                f"Avg({LOG_INTERVAL}): {recent:6.1f} | "
                f"Loss: {loss:.4f}"
            )

        # 保存模型
        if (episode + 1) % SAVE_INTERVAL == 0:
            agent.save(os.path.join(MODEL_DIR, f"model_{episode + 1}.pth"))

        # 提前终止：连续 10 个 episode 达到满分
        if len(rewards_history) >= 10 and np.mean(rewards_history[-10:]) >= env.unwrapped.spec.reward_threshold:
            logger.info(f"✅ Solved in {episode + 1} episodes!")
            agent.save(os.path.join(MODEL_DIR, "model_solved.pth"))
            break

    env.close()
    logger.info("Training completed!")


if __name__ == '__main__':
    train()
