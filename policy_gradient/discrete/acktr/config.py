"""
ACKTR 配置文件 — Kronecker 分解信任区域优化
"""

# 环境
ENV_NAME = 'CartPole-v1'
SEED = 42

# 网络
HIDDEN_SIZES = [64, 64]

# 训练超参数
LR = 1e-2                  # 学习率
GAMMA = 0.99               # 折扣因子
VF_COEF = 0.5              # 价值网络损失系数
KL_THRESHOLD = 0.01        # KL 散度信任区域阈值
MAX_EPISODES = 1000        # 最大训练回合数
MAX_STEPS = 500            # 每回合最大步数

# 日志
LOG_DIR = './logs'
LOG_INTERVAL = 10          # 每 N 回合打印一次
SAVE_INTERVAL = 100        # 每 N 回合保存模型
MODEL_DIR = './models'

# 设备
DEVICE = 'cuda'
