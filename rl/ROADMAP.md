# RL 实现路线图

基于已实现的算法，按难度与依赖关系规划后续实现顺序。

---

## Phase 1：补全 Actor-Critic 连续控制三件套

当前已有 DDPG，下一步完成现代 off-policy 连续控制标准配置。

### 1.1 TD3 — Twin Delayed DDPG
**依赖**：`ddpg.jl`
**文件**：`td3.jl`

核心改进（相比 DDPG）：
- 双 Critic 网络，取 min 消除过估计
- 延迟策略更新（每 2 步 Critic 更新才更新 Actor）
- 目标策略平滑：目标动作加截断噪声

```
关键结构：
  TD3Agent
    actor / actor_target
    critic1, critic2 / critic1_target, critic2_target
    policy_noise, noise_clip, policy_delay
```

环境：Pendulum（连续）

---

### 1.2 SAC — Soft Actor-Critic
**依赖**：`td3.jl`（概念上），`ppo.jl`（熵正则思路）
**文件**：`sac.jl`

核心机制：
- 最大熵目标：`J = E[r + α·H(π)]`
- 可学习温度参数 α（自动调节）
- 双 Critic（同 TD3）+ 重参数化技巧（rsample）
- 适用于连续和离散动作空间

```
关键函数：
  reparameterize(μ, log_std)  → (action, log_prob)
  update_temperature!(agent)
```

环境：Pendulum → HalfCheetah（如接入 MuJoCo）

---

## Phase 2：Rainbow DQN 完整体

已实现 Rainbow 的多数组件，缺 IQN（隐式分位数网络）作为 Distributional 升级版。

### 2.1 IQN — Implicit Quantile Network
**依赖**：`distributional_dqn.jl`
**文件**：`iqn.jl`

核心改进：
- 不预设固定分位数（C51 的 51 个 atoms），而是随机采样分位数 τ ∈ (0,1)
- 用余弦嵌入将 τ 编码，与状态特征融合
- 损失函数：分位数 Huber 损失（quantile regression loss）

```
关键结构：
  IQNNetwork
    feature_net   # 状态编码
    cos_embedding # τ 嵌入
    output_net
  sample_quantiles(n) → τ ∈ [0,1]^n
```

完成后可将所有组件组合为完整 Rainbow：
`Rainbow = DoubleDQN + DuelingDQN + PER + NStepDQN + NoisyDQN + IQN`

---

## Phase 3：模型基强化学习入门

### 3.1 Dyna-Q
**依赖**：`q_learning.jl`
**文件**：`dyna_q.jl`

核心机制：
- 用真实经验学习 Q 值（同 Q-Learning）
- 同时学习环境模型 `(s,a) → (s', r)`
- 每步真实交互后用模型做 k 次虚拟规划（planning steps）

```
关键结构：
  DynaQAgent
    Q_table
    model::Dict{(s,a), (s', r)}  # 表格模型
    n_planning::Int
```

---

### 3.2 MBPO — Model-Based Policy Optimization（进阶）
**依赖**：`sac.jl`, `dyna_q.jl`（思路）
**文件**：`mbpo.jl`

核心机制：
- 用神经网络集成（ensemble）学习概率动力学模型
- 用模型生成短程 rollout 扩充 replay buffer
- SAC 在真实 + 虚拟数据上优化策略

---

## Phase 4：探索与好奇心

### 4.1 ICM — Intrinsic Curiosity Module
**依赖**：任意 actor-critic（推荐 `ppo.jl`）
**文件**：`icm.jl`

核心机制：
- 前向模型：`f(φ(s), a) → φ̂(s')`，预测误差作为内在奖励
- 逆向模型：`g(φ(s), φ(s')) → â`，学习特征空间
- 内在奖励 + 外在奖励联合驱动 PPO

```
关键结构：
  ICMModule
    feature_encoder
    forward_model
    inverse_model
  intrinsic_reward(s, a, s_next)
```

---

### 4.2 RND — Random Network Distillation
**依赖**：`ppo.jl`
**文件**：`rnd.jl`

比 ICM 更简单：
- 固定随机目标网络 + 可训练预测网络
- 预测误差即好奇心（新状态误差大）
- 需要对内在/外在回报分别做归一化

---

## Phase 5：多智能体（MARL）

### 5.1 MADDPG — Multi-Agent DDPG
**依赖**：`ddpg.jl`
**文件**：`maddpg.jl`

- 每个 agent 有独立 Actor（只看自己观测）
- Critic 是中心化的（见所有 agent 的观测+动作）
- 适合合作/竞争混合场景

### 5.2 QMIX（合作型）
**依赖**：`dqn.jl` 系列
**文件**：`qmix.jl`

- 每个 agent 局部 Q 网络
- 混合网络（mixing network）单调地组合为全局 Q
- IGM 条件保证局部 argmax = 全局 argmax

---

## Phase 6：离线强化学习（Offline RL）

### 6.1 BCQ — Batch-Constrained Q-Learning
**文件**：`bcq.jl`

- 用 VAE 学习行为策略的支撑集
- 从支撑集采样候选动作，选最优
- 避免分布外动作的过估计

### 6.2 CQL — Conservative Q-Learning
**文件**：`cql.jl`

- 在标准 Bellman 损失上加惩罚项：压低 OOD 动作的 Q 值
- 实现简单，只需在 SAC/TD3 基础上加正则

---

## 实现优先级建议

```
立即 ──► TD3 → SAC
           ↓
近期  ──► IQN (Rainbow 补全)
           ↓
中期  ──► Dyna-Q → ICM/RND
           ↓
长期  ──► MBPO → MADDPG → CQL
```

---

## 环境扩展建议

| 当前 | 建议扩展 | 用途 |
|------|---------|------|
| SimpleGridWorld | MiniGrid.jl | 稀疏奖励、探索测试 |
| CartPole | Acrobot, MountainCar | 经典控制对比 |
| Pendulum | HalfCheetah (MuJoCo) | 连续控制 benchmark |
| 自定义 | 自定义机器人环境 | 实际应用迁移 |
