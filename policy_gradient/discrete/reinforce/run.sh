#!/bin/bash
# REINFORCE 训练启动脚本

set -e

echo "=== REINFORCE Training ==="
echo "Environment: CartPole-v1"
echo ""

python train.py

echo ""
echo "=== Visualization ==="
python utils.py --output ./logs/rewards.png
