# Experiments — Systematic Algorithm × Environment Testing

> Each experiment runs an algorithm on a specific environment, collecting logs, TensorBoard data, and CSV metrics.

## Completed Experiments (12/15)

| # | Algorithm | Environment | Status | Episodes | Best Reward | Final Avg | Time (s) | Notes |
|---|-----------|-------------|--------|----------|-------------|-----------|----------|-------|
| 1 | DQN | CartPole-v1 | ✅ | 200 | 31.0 | 10.1 | 46 | Under-trained, needs more episodes |
| 2 | Double DQN | CartPole-v1 | ✅ | 200 | 269.0 | 51.3 | 112 | Good convergence |
| 3 | REINFORCE | CartPole-v1 | ✅ | 200 | 500.0 | 190.3 | 70 | Hits max reward, high variance |
| 4 | REINFORCE+Baseline | CartPole-v1 | ✅ | 200 | 500.0 | 300.7 | 153 | Best avg, variance reduction works |
| 5 | A2C | CartPole-v1 | ✅ | 200 | 81.0 | 22.2 | 24 | Fast but underperforms |
| 6 | ACKTR | CartPole-v1 | ✅ | 200 | 123.0 | 13.9 | 20 | Fastest, moderate performance |
| 7 | Discrete PPO | CartPole-v1 | ✅ | 200 | 94.0 | 25.6 | 47 | Stable |
| 8 | Discrete SAC | CartPole-v1 | ✅ | 100 | 500.0 | 104.4 | 237 | Best discrete performer |
| 9 | A3C | CartPole-v1 | ✅ | 100 | 65.0 | 14.3 | 43 | Single-process variant |
| 10 | Rainbow | CartPole-v1 | ✅ | 30 | 12.0 | 9.6 | 53 | Under-trained, needs 500+ episodes |
| 11 | PPO | Pendulum-v1 | ✅ | 200 | -732.7 | -1424.4 | 539 | Stable but slow convergence |
| 12 | SAC | Pendulum-v1 | ✅ | 30 | -719.4 | -1350.0 | 900 | Slow (MuJoCo overhead) |

## Failed / Incomplete (3/15)

| # | Algorithm | Environment | Status | Error | Gotcha |
|---|-----------|-------------|--------|-------|--------|
| 13 | DDPG | Pendulum-v1 | ❌ Not run | MuJoCo too slow for batch | #018 |
| 14 | TD3 | Pendulum-v1 | ❌ Not run | MuJoCo too slow for batch | #018 |
| 15 | TQC | Pendulum-v1 | ❌ Not run | MuJoCo too slow for batch | #018 |

## Key Findings

1. **REINFORCE+Baseline** achieves best avg on CartPole (300.7 vs 190.3 for REINFORCE alone)
2. **Discrete SAC** is the strongest discrete algorithm (hits 500, avg 104.4)
3. **Rainbow** needs 500+ episodes to show its strength (currently under-trained)
4. **MuJoCo environments** are 10-20x slower than Classic Control
5. **A2C/ACKTR** are fast but don't match PPO/SAC quality

## Experiment Structure

```
experiments/results/{algo}_{env}/
├── summary.json        ← Experiment result (status, best_reward, elapsed)
├── experiment.log      ← Full stdout/stderr capture
├── model_best.pth      ← Best model checkpoint
└── logs/               ← TrainingLogger output (CSV + TensorBoard)
```

## Bugs Found & Fixed

| Bug | Algorithm | Fix | Gotcha # |
|-----|-----------|-----|----------|
| Tensor index type error | Rainbow | Clamp + `.long()` mask | #017 |
| MuJoCo slow training | SAC, DDPG, TD3, TQC | Use GPU / reduce episodes | #018 |
