# Gymnasium 环境分类

> 按 **动作空间类型** 分为离散 (Discrete) 和连续 (Continuous) 两大类

---

## 🔵 离散动作环境 (Discrete)

动作空间为 `Discrete(n)`，可执行 n 个离散动作。

### Classic Control

| 环境 | 动作数 | 状态维 | 说明 | 难度 |
|------|--------|--------|------|------|
| `CartPole-v1` | 2 (左/右推力) | 4 | 倒立摆，RL 入门必修 | ⭐ |
| `CartPole-v0` | 2 (左/右推力) | 4 | 旧版（已弃用，建议用 v1） | ⭐ |
| `MountainCar-v0` | 3 (左推/不推/右推) | 2 | 爬坡，稀疏奖励 | ⭐⭐ |
| `Acrobot-v1` | 3 (加矩 -1/0/+1) | 6 | 双摆，更复杂的摆锤 | ⭐⭐⭐ |

### Box2D

| 环境 | 动作数 | 状态维 | 说明 | 难度 |
|------|--------|--------|------|------|
| `LunarLander-v3` | 4 (无引擎/主引擎/左转/右转) | 8 | 登月着陆，经典离散 RL 测试 | ⭐⭐ |
| `CarRacing-v3` | — | (96,96,3) | ⚠️ 实际为连续动作，见下方 | — |

> ⚠️ `CarRacing-v3` 虽归类在 Box2D，但动作空间为 `Box(3,)` 连续型（转向/油门/刹车）
> `BipedalWalker` 系列全部为连续动作

### Atari (ALE)

| 游戏 | 动作数 | 输入 | 类型 | 难度 |
|------|--------|------|------|------|
| `ALE/Pong-v5` | 6 | (210,160,3) | 弹球对战 | ⭐ |
| `ALE/Breakout-v5` | 4 | (210,160,3) | 打砖块 | ⭐⭐ |
| `ALE/SpaceInvaders-v5` | 6 | (210,160,3) | 太空侵略者 | ⭐⭐ |
| `ALE/MsPacman-v5` | 9 | (210,160,3) | 吃豆人 | ⭐⭐⭐ |
| `ALE/Asteroids-v5` | 6 | (210,160,3) | 小行星 | ⭐⭐ |
| `ALE/BattleZone-v5` | 18 | (210,160,3) | 坦克大战 | ⭐⭐⭐ |
| `ALE/Alien-v5` | 18 | (210,160,3) | 异形 | ⭐⭐⭐ |
| `ALE/Asterix-v5` | 18 | (210,160,3) | 阿斯特里克斯 | ⭐⭐⭐ |
| `ALE/BankHeist-v5` | 18 | (210,160,3) | 银行劫案 | ⭐⭐⭐ |
| `ALE/BeamRider-v5` | 9 | (210,160,3) | 射击 | ⭐⭐⭐ |
| `ALE/Berzerk-v5` | 18 | (210,160,3) | 迷宫射击 | ⭐⭐⭐ |
| `ALE/Bowling-v5` | 6 | (210,160,3) | 保龄球 | ⭐⭐ |
| `ALE/Boxing-v5` | 18 | (210,160,3) | 拳击 | ⭐⭐ |
| `ALE/Centipede-v5` | 18 | (210,160,3) | 蜈蚣 | ⭐⭐ |
| `ALE/ChopperCommand-v5` | 18 | (210,160,3) | 直升机 | ⭐⭐ |
| `ALE/CrazyClimber-v5` | 5 | (210,160,3) | 疯狂攀爬 | ⭐⭐ |
| `ALE/Crossbow-v5` | 18 | (210,160,3) | 十字弓 | ⭐⭐ |
| `ALE/Defender-v5` | 18 | (210,160,3) | 防御者 | ⭐⭐⭐ |
| `ALE/DemonAttack-v5` | 6 | (210,160,3) | 恶魔攻击 | ⭐⭐ |
| `ALE/DoubleDunk-v5` | 18 | (210,160,3) | 双人扣篮 | ⭐⭐ |
| `ALE/ElevatorAction-v5` | 5 | (210,160,3) | 电梯行动 | ⭐⭐ |
| `ALE/Enduro-v5` | 9 | (210,160,3) | 耐力赛 | ⭐⭐ |
| `ALE/FishingDerby-v5` | 18 | (210,160,3) | 钓鱼 | ⭐⭐ |
| `ALE/Freeway-v5` | 3 | (210,160,3) | 过马路 | ⭐ |
| `ALE/Frogger-v5` | 6 | (210,160,3) | 青蛙过河 | ⭐⭐ |
| `ALE/Frostbite-v5` | 18 | (210,160,3) | 冰冻 | ⭐⭐⭐ |
| `ALE/Gopher-v5` | 5 | (210,160,3) | 土拨鼠 | ⭐⭐ |
| `ALE/Gravitar-v5` | 18 | (210,160,3) | 引力 | ⭐⭐⭐ |
| `ALE/Hero-v5` | 18 | (210,160,3) | 英雄 | ⭐⭐⭐ |
| `ALE/IceHockey-v5` | 18 | (210,160,3) | 冰球 | ⭐⭐⭐ |
| `ALE/Jamesbond-v5` | 18 | (210,160,3) | 詹姆斯邦德 | ⭐⭐⭐ |
| `ALE/Kangaroo-v5` | 18 | (210,160,3) | 袋鼠 | ⭐⭐⭐ |
| `ALE/KungFuMaster-v5` | 14 | (210,160,3) | 功夫大师 | ⭐⭐⭐ |
| `ALE/MontezumaRevenge-v5` | 18 | (210,160,3) | 蒙特祖玛的复仇 | ⭐⭐⭐⭐⭐ |
| `ALE/MsPacman-v5` | 9 | (210,160,3) | 吃豆人小姐 | ⭐⭐⭐ |
| `ALE/NameThisGame-v5` | 7 | (210,160,3) | 命名游戏 | ⭐⭐ |
| `ALE/Pitfall-v5` | 18 | (210,160,3) | 陷阱 | ⭐⭐⭐ |
| `ALE/Pong-v5` | 6 | (210,160,3) | 乒乓 | ⭐ |
| `ALE/Pooyan-v5` | 6 | (210,160,3) | 噗哟 | ⭐⭐ |
| `ALE/PrivateEye-v5` | 18 | (210,160,3) | 私家侦探 | ⭐⭐⭐ |
| `ALE/Qbert-v5` | 6 | (210,160,3) | Q伯特 | ⭐⭐ |
| `ALE/Riverraid-v5` | 7 | (210,160,3) | 河流突袭 | ⭐⭐⭐ |
| `ALE/RoadRunner-v5` | 8 | (210,160,3) | 快跑者 | ⭐⭐ |
| `ALE/Robotank-v5` | 8 | (210,160,3) | 机器坦克 | ⭐⭐ |
| `ALE/Seaquest-v5` | 7 | (210,160,3) | 海洋探险 | ⭐⭐ |
| `ALE/Skiing-v5` | 3 | (210,160,3) | 滑雪 | ⭐⭐ |
| `ALE/Solaris-v5` | 18 | (210,160,3) | 太阳神 | ⭐⭐⭐ |
| `ALE/SpaceInvaders-v5` | 6 | (210,160,3) | 太空侵略者 | ⭐⭐ |
| `ALE/StarGunner-v5` | 18 | (210,160,3) | 星际炮手 | ⭐⭐⭐ |
| `ALE/Tennis-v5` | 18 | (210,160,3) | 网球 | ⭐⭐⭐ |
| `ALE/TimePilot-v5` | 10 | (210,160,3) | 时空飞行员 | ⭐⭐⭐ |
| `ALE/UpNDown-v5` | 6 | (210,160,3) | 上下 | ⭐⭐ |
| `ALE/Venture-v5` | 18 | (210,160,3) | 探险 | ⭐⭐⭐ |
| `ALE/VideoPinball-v5` | 9 | (210,160,3) | 弹珠台 | ⭐⭐ |
| `ALE/WizardOfWor-v5` | 9 | (210,160,3) | 巫师 | ⭐⭐ |
| `ALE/YarsRevenge-v5` | 18 | (210,160,3) | 亚尔斯的复仇 | ⭐⭐⭐ |
| `ALE/Zaxxon-v5` | 18 | (210,160,3) | 扎克斯 | ⭐⭐⭐ |

> 共 **104 个 Atari 环境**，动作数 3-18 不等，全部为 `Discrete(n)`

---

## 🟢 连续动作环境 (Continuous)

动作空间为 `Box(low, high, (n,), float32)`，每个维度在连续区间内取值。

### Classic Control

| 环境 | 动作空间 | 状态维 | 说明 | 难度 |
|------|---------|--------|------|------|
| `MountainCarContinuous-v0` | `Box(-1, 1, (1,))` 推力 | 2 | 连续推力爬坡，比离散版更细腻 | ⭐⭐ |
| `Pendulum-v1` | `Box(-2, 2, (1,))` 扭矩 | 3 | 倒立摆连续版，MuJoCo 入门替代 | ⭐ |

### Box2D

| 环境 | 动作空间 | 状态维 | 说明 | 难度 |
|------|---------|--------|------|------|
| `LunarLanderContinuous-v3` | `Box(-1, 1, (2,))` 推力+方向 | 8 | 连续推力登月，更精细的控制 | ⭐⭐ |
| `BipedalWalker-v3` | `Box(-1, 1, (4,))` 四关节 | 24 | 双足行走，经典连续控制 | ⭐⭐⭐ |
| `BipedalWalkerHardcore-v3` | `Box(-1, 1, (4,))` 四关节 | 24 | 带陷阱的硬核版 | ⭐⭐⭐⭐ |
| `CarRacing-v3` | `Box(-1, 1, (3,))` 转向/油门/刹车 | (96,96,3) | 像素输入赛车，需 CNN | ⭐⭐⭐ |

### MuJoCo

| 环境 | 动作空间 | 状态维 | 说明 | 难度 |
|------|---------|--------|------|------|
| `InvertedPendulum-v4` | `Box(-3, 3, (1,))` 力 | 4 | 倒立摆，最简单的 MuJoCo | ⭐ |
| `InvertedDoublePendulum-v5` | `Box(-1, 1, (1,))` 力 | 9 | 双倒立摆，非线性更强 | ⭐⭐ |
| `Reacher-v5` | `Box(-1, 1, (2,))` 二维臂 | 10 | 双臂到达目标 | ⭐⭐ |
| `Swimmer-v4` | `Box(-1, 1, (2,))` 游泳关节 | 8 | 水中游泳前进 | ⭐⭐ |
| `Hopper-v4` | `Box(-1, 1, (3,))` 三关节 | 11 | 单腿跳跃 | ⭐⭐⭐ |
| `HalfCheetah-v4` | `Box(-1, 1, (6,))` 六关节 | 17 | 半猎豹奔跑 | ⭐⭐⭐ |
| `Walker2d-v4` | `Box(-1, 1, (6,))` 六关节 | 17 | 双足行走 2D | ⭐⭐⭐ |
| `Ant-v4` | `Box(-1, 1, (8,))` 八关节 | 27 | 四足蚂蚁 | ⭐⭐⭐⭐ |
| `Humanoid-v4` | `Box(-0.4, 0.4, (17,))` 17 关节 | 376 | 人形站立行走，最复杂 | ⭐⭐⭐⭐⭐ |
| `Pusher-v5` | `Box(-2, 2, (7,))` 7 自由度 | 23 | 机器人推物 | ⭐⭐⭐ |
| `HumanoidStandup-v4` | `Box(-0.4, 0.4, (17,))` 17 关节 | 376 | 人形从地面站起 | ⭐⭐⭐⭐⭐ |

> ⚠️ v2/v3 版本的 MuJoCo 环境已迁移到 `gymnasium-robotics`，当前仅 v4/v5 可用
> 所有 MuJoCo 连续环境均为 `Box` 连续动作空间，归一化到 [-1, 1] 或 [-3, 3]

---

## 📊 动作空间汇总

| 类别 | 离散数量 | 连续数量 | 典型算法 |
|------|---------|---------|---------|
| Classic Control | 3 (CartPole, MountainCar, Acrobot) | 2 (MC-Continuous, Pendulum) | DQN / REINFORCE / PPO |
| Box2D | 1 (LunarLander-v3) | 4 (LL-Cont, BW, BWH, CarRacing) | DQN / SAC / PPO |
| Atari | **104** | 0 | DQN / PPO / Rainbow |
| MuJoCo | 0 | **11** | SAC / PPO / TD3 / DDPG |
| **总计** | **108** | **17** | — |

---

## 🔗 环境 × 算法推荐矩阵

| 环境 | 推荐算法 | 理由 |
|------|---------|------|
| CartPole-v1 | **DQN** → **PPO** | 入门，DQN 几分钟即可收敛 |
| MountainCar-v0 | DQN / REINFORCE | 稀疏奖励，需要耐心探索 |
| LunarLander-v3 | DQN / PPO | 离散版经典测试 |
| Pendulum-v1 | SAC / DDPG | 最简单的连续控制 |
| HalfCheetah-v4 | SAC / PPO / TD3 | 连续控制标杆 |
| Humanoid-v4 | SAC / PPO | 最复杂环境，计算密集 |
| Pong-v5 | DQN (Atari) | Atari 入门游戏 |
| Breakout-v5 | DQN / Rainbow | Atari 经典 |
| CarRacing-v3 | SAC / PPO + CNN | 像素输入需卷积网络 |
| BipedalWalker-v3 | SAC / TD3 / PPO | 高维连续控制 |
| HumanoidStandup-v4 | SAC / PPO | 从躺倒到站立，奖励稀疏 |

---

## 💡 环境选型建议

```
刚入门？
  ├── 离散：CartPole-v1 → MountainCar-v0 → LunarLander-v3
  └── 连续：Pendulum-v1 → MountainCarContinuous-v0 → HalfCheetah-v4

想做 Atari？
  └── Pong → Breakout → SpaceInvaders → ... (按难度递增)

想刷 SOTA？
  ├── 离散：Atari 104 环境 + Rainbow / PPO
  └── 连续：MuJoCo 14 环境 + SAC / TD3

计算资源有限？
  └── Classic Control (秒级训练) > Box2D (分钟级) > Atari (小时级) > MuJoCo (小时-天级)
```
