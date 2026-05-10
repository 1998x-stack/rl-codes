# A3C — Asynchronous Advantage Actor-Critic

> 异步多 worker 的 Actor-Critic

## 核心思想

多个 worker 并行与环境交互，各自计算梯度并异步更新全局网络。

```
Worker 1: env₁ → gradients → global_net ← gradients ← env₂: Worker 2
Worker 3: env₃ → gradients → global_net ← gradients ← env₄: Worker 4
```

## 优势

- 无需经验回放（天然 decorrelate）
- 硬件利用率高（CPU 多核）
- 探索更充分（不同 worker 不同策略）

## 推荐环境

- `CartPole-v1` — 快速验证
- `ALE/Breakout-v5` — A3C 原始论文环境

## 文件结构

```
a3c/
├── policy.py             # 全局 Actor + Critic 网络
├── worker.py             # Worker 进程
├── a3c_trainer.py        # 全局协调器
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Mnih et al. (2016). "Asynchronous Methods for Deep Reinforcement Learning."
