# config.py
"""
NAF (Normalized Advantage Function) 超参数配置
"""

# 超参数
GAMMA = 0.99                     # 折扣因子
LEARNING_RATE = 0.001            # 学习率
BATCH_SIZE = 64                  # 批量大小
BUFFER_SIZE = 10000              # 回放缓冲区大小
TARGET_UPDATE_FREQ = 1000        # 目标网络更新频率

# 探索噪声
NOISE_STD = 0.3                  # 初始噪声标准差
NOISE_MIN = 0.05                 # 最小噪声
NOISE_DECAY = 0.999              # 噪声衰减

# 网络配置
HIDDEN_SIZES = [64, 64]          # 隐藏层大小

# 训练配置
MAX_EPISODES = 1000              # 最大训练回合数
MAX_STEPS = 200                  # 每回合最大步数

# 环境配置
ENV_NAME = 'Pendulum-v1'         # 默认环境
