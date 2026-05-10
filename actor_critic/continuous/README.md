# Actor-Critic / Continuous

Actor + Critic 联合学习，适配连续动作空间。这是 RL 算法最成熟的象限。

## 已有实现

### SAC (v2) — `sac/` ✅ 推荐
- **环境**: Humanoid-v5
- **API**: gymnasium
- **架构**: 独立 `actor.py` + `critic.py` (双 Critic)
- **特性**: soft update, entropy regularization, tensorboardX
- **状态**: 完整可用

### SAC (v1) — `sac_v1/` ⚠️ 待修复
- **环境**: Humanoid-v4
- **API**: gym (旧)
- **架构**: `networks.py` (ActorNetwork, QNetwork, ValueNetwork)
- **问题**: `ActorNetwork` 类在 `networks.py` 中缺失，`sac_agent.py` 引用报错
- **状态**: 不完整

### PPO — `ppo/` ✅
- **环境**: Humanoid-v4
- **API**: gym (旧)
- **架构**: `policy.py` (共享 backbone, Actor + Critic heads)
- **特性**: GAE, clipped surrogate loss, 已保存 10 个 checkpoint
- **状态**: 完整可用，有训练日志和模型
