# config.py
"""
C51 (Categorical DQN) 超参数配置
"""

# 超参数
GAMMA = 0.99                     # 折扣因子
LEARNING_RATE = 0.001            # 学习率
BATCH_SIZE = 32                  # 批量大小
BUFFER_SIZE = 10000              # 回放缓冲区大小
TARGET_UPDATE_FREQ = 1000        # 目标网络更新频率
EPSILON_START = 1.0              # 初始探索率
EPSILON_MIN = 0.1                # 最小探索率
EPSILON_DECAY = 0.995            # 探索率衰减

# C51 特有参数
N_ATOMS = 51                     # 原子数量
V_MIN = -10.0                    # 最小Q值
V_MAX = 10.0                     # 最大Q值

# 网络配置
HIDDEN_SIZES = [64, 64]          # 隐藏层大小

# 训练配置
MAX_EPISODES = 500               # 最大训练回合数
MAX_STEPS = 500                  # 每回合最大步数

# 环境配置
ENV_NAME = 'CartPole-v1'         # 默认环境
