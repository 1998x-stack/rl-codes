# train.py
"""
Dueling DQN 训练脚本

Usage:
    python train.py
"""

import gymnasium as gym
from rl_core.factory import AgentFactory
from config import ENV_NAME, MAX_EPISODES, MAX_STEPS


def train_dueling_dqn(env_name: str, episodes: int, max_steps: int):
    """训练 Dueling DQN 智能体"""
    factory = AgentFactory()
    agent = factory.create("dueling_dqn", env_name)
    env = gym.make(env_name)

    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0.0

        for step in range(max_steps):
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store(state, action, reward, next_state, done)
            agent.update()

            state = next_state
            total_reward += reward

            if done:
                break

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode+1}: reward={total_reward:.1f}")

    env.close()
    agent.save("dueling_dqn_checkpoint.pt")
    print("Training complete. Model saved.")


if __name__ == "__main__":
    train_dueling_dqn(ENV_NAME, MAX_EPISODES, MAX_STEPS)
