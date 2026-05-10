# SAC — Soft Actor-Critic (v2)

> 最大熵 Actor-Critic，连续动作 SOTA

## 环境

- **Humanoid-v5**
- **API**: `gymnasium` (推荐)

## 架构

```
Actor Network    → (μ, log_std) → Gaussian policy
Critic Network 1 → (s, a) → Q₁(s,a)
Critic Network 2 → (s, a) → Q₂(s,a)
Target Critic 1  → soft update
Target Critic 2  → soft update
```

## 关键特性

- **双 Critic**：取 min(Q₁, Q₂) 缓解过高估计
- **Soft Update**：τ = 0.005 软更新 target network
- **Entropy Regularization**：α = 0.2 自动温度调节
- **TensorBoardX**：训练可视化

## 超参数

| 参数 | 值 |
|------|-----|
| Actor Hidden | [256, 256] |
| Critic Hidden | [256, 256] |
| Batch Size | 256 |
| LR | 3e-4 |
| γ | 0.99 |
| τ | 0.005 |
| α | 0.2 |
| Replay Buffer | 1,000,000 |

## 运行

```bash
python main.py
```

## 状态

✅ 完整可用，使用 gymnasium API
