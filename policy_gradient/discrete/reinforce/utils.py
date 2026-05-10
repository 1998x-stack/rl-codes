"""
REINFORCE 训练可视化与工具函数
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from loguru import logger


def plot_rewards(rewards, window=10, save_path=None):
    """
    绘制训练奖励曲线。

    Args:
        rewards (list): 每回合奖励列表
        window (int): 滑动平均窗口大小
        save_path (str): 保存路径，None 则显示
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # 原始奖励
    ax.plot(rewards, alpha=0.3, color='gray', label='Episode Reward')

    # 滑动平均
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax.plot(
            range(window - 1, len(rewards)),
            moving_avg,
            color='blue',
            linewidth=2,
            label=f'{window}-Episode Moving Average'
        )

    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('REINFORCE Training Progress')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


if __name__ == '__main__':
    # 从日志文件解析奖励数据（简单示例）
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=str, default='./logs/train.log')
    parser.add_argument('--output', type=str, default='./logs/rewards.png')
    args = parser.parse_args()

    # 解析 log 文件提取 rewards
    rewards = []
    log_path = Path(args.log)
    if log_path.exists():
        for line in log_path.open('r'):
            if 'Reward:' in line:
                try:
                    parts = line.split('|')
                    for p in parts:
                        if 'Reward:' in p:
                            val = float(p.split('Reward:')[1].strip())
                            rewards.append(val)
                except (ValueError, IndexError):
                    continue

        if rewards:
            plot_rewards(rewards, save_path=args.output)
        else:
            logger.warning(f"No rewards found in {args.log}")
    else:
        logger.warning(f"Log file not found: {args.log}")
