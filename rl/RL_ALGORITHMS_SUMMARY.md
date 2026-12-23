# RL算法实现总结

本文档总结了此代码库中已实现的强化学习算法，以及常见但尚未实现的算法。

从 [JuliaFunRL](rl_final.jl) 加载全部接口。带链接的文件是当前实现，括号中未链接的文件名仅记录旧 Pluto notebook 的来源。部分旧方法只提供损失或求解器，可用接口见[模块报告](OPTIMIZATION_REPORT.md)。

[八种新增算法的训练与验证](../examples/RL_CONTROL.md)提供五个可独立运行的 CPU 示例，覆盖连续控制、离线决策、回报分布和表格规划。

## 已实现的算法

### 一、基于价值的方法 (Value-Based Methods)

#### 1. 表格型方法
- **Q-Learning** (`q_learning.jl`)
  - Off-policy时序差分学习
  - 使用表格存储Q值
  - 适用于离散、小规模状态空间

- **SARSA** (`sarsa.jl`)
  - On-policy时序差分学习
  - 与Q-Learning的唯一区别：使用实际执行的动作更新Q值

- **Expected SARSA** 和 **Dyna-Q**（[表格更新与规划](planning.jl)）
  - `expected_sarsa_update!` 对 ε-greedy 策略求期望，无须抽取下一动作。
  - `DynaQModel` 保存每个状态动作对最近一次观测，`dyna_q_update!` 结合真实转移和模型规划。

#### 2. 深度Q网络系列 (DQN Family)
- **DQN** (`dqn.jl`)
  - 基础深度Q网络
  - Experience Replay + Target Network
  - ε-greedy探索策略

- **Double DQN** (`double_dqn.jl`)
  - 解决Q值过估计问题
  - 动作选择与评估解耦

- **Dueling DQN** (`dueling_dqn.jl`)
  - V(s) + A(s,a)双流架构
  - 更好的状态价值学习

- **Dueling Double DQN** (`dueling_double_dqn.jl`)
  - 结合Dueling和Double DQN的优点

- **Noisy DQN** (`noisy_dqn.jl`)
  - NoisyNet层实现参数空间探索
  - 自适应的、状态依赖的探索

- **N-step DQN** (`nstep_dqn.jl`)
  - 使用N步回报 (n=3)
  - 平衡偏差与方差

- **Distributional DQN (C51)** (`distributional_dqn.jl`)
  - 建模价值分布而非期望
  - 51个原子，交叉熵损失
  - 投影算法处理Bellman更新

- **PER + Dueling Double DQN** (`per_dueling_double_dqn.jl`)
  - Prioritized Experience Replay
  - SumTree数据结构实现O(log n)采样
  - 重要性采样权重修正偏差

- **Warm-start DQN** (`warm_start_dqn.jl`)
  - 正交初始化
  - 预填充replay buffer

- **QR-DQN**（[分位数回归](quantile_dqn.jl)）
  - `quantile_dqn_update!` 支持 Double 动作选择、多步目标和带权分位数 Huber 损失。

- **Rainbow DQN**（[网络](rainbow_network.jl) · [训练](rainbow.jl)）
  - `RainbowNetwork` 在每个原子上分离价值和优势，使用因子化噪声层。
  - `rainbow_replay_update!` 串联优先回放、Double 动作选择、C51 多步投影和 KL 优先级回写。

### 二、策略梯度方法 (Policy Gradient Methods)

- **REINFORCE** (`reinforce.jl`)
  - 最基础的策略梯度算法
  - 蒙特卡洛回报
  - 回报归一化作为baseline

- **Policy Gradient** (`policy_gradient.jl`)
  - 策略梯度定理的直接实现
  - `∇J(θ) = E[∇log π(a|s) * G_t]`

### 三、Actor-Critic方法

- **A2C** (`a2c.jl`)
  - Advantage Actor-Critic
  - Actor和Critic共享特征层
  - 使用n-step回报 (n=20)
  - 熵正则化

- **PPO** (`ppo.jl`)
  - Proximal Policy Optimization
  - Clipped surrogate objective (ε=0.2)
  - GAE(λ=0.95)优势估计
  - 独立的Actor和Critic网络
  - 多轮mini-batch更新 (4 epochs)
  - 梯度裁剪、值函数裁剪等工程优化

- **TRPO** (`trpo.jl`)
  - Trust Region Policy Optimization
  - KL散度约束 (δ=0.01)
  - 共轭梯度法求解Fisher向量积
  - 回溯线搜索
  - 数学上最严格的信赖域方法

### 四、Off-Policy Actor-Critic

- **ACER** (`acer.jl`)
  - Actor-Critic with Experience Replay
  - 截断重要性采样 + 偏差修正
  - KL信赖域惩罚
  - Polyak平均策略
  - Episode级别replay
  - replay_ratio=4

- **Retrace(λ)** (`retrace.jl`)
  - 安全的off-policy修正算法
  - 截断重要性比率: `c = min(1, ρ)`
  - 保证有界方差

### 五、连续动作空间

- **DDPG** (`ddpg.jl`)
  - Deep Deterministic Policy Gradient
  - 确定性策略
  - Actor输出连续动作
  - Critic评估[state; action]
  - Ornstein-Uhlenbeck噪声探索
  - 软更新target network (τ=0.005)

- **SAC**（[最大熵控制](sac.jl)）
  - tanh 高斯重参数化、双 Q、目标网络、固定或自动调节的温度。

- **TD3**（[双评论家与延迟策略](td3.jl)）
  - 目标动作平滑、双 Q 取小、延迟更新策略和三个目标网络。

### 六、离线强化学习

- **离散 CQL** 和 **离散 IQL**（[训练接口](offline_rl.jl)）
  - `cql_update!` 在 DQN 目标上增加对未记录动作高估的惩罚。
  - `iql_update!` 同时拟合双 Q、非对称平方损失下的 V 和优势加权的行为克隆策略。

### 七、RLHF/LLM对齐算法

- **GRPO** (`grpo.jl`)
  - Group Relative Policy Optimization
  - 无需Critic网络
  - 组内采样 (group_size=8)
  - 组均值作为baseline
  - 适用于"评估容易、价值建模难"的场景

- **DPO** (`dpo.jl`)
  - Direct Preference Optimization
  - 直接从偏好对学习
  - 无需显式奖励模型
  - 参考策略防止过度偏离
  - β=0.1控制KL惩罚强度

---

## 未实现的常见算法

### 一、Value-Based方法的扩展

#### 1. 回报分布建模

- **IQN** (Implicit Quantile Networks)
  - 隐式分位数网络
  - 更灵活的分布表示
  
- **FQF** (Fully parameterized Quantile Function)
  - 可学习的分位数位置

#### 2. 分布式训练
- **Ape-X DQN**
  - 分布式优先经验回放
  - Actor-Learner架构

- **R2D2**
  - Recurrent Replay Distributed DQN
  - 处理部分可观测环境

### 二、连续控制算法

- **Continuous PPO**
  - 当前PPO可能只针对离散动作
  - 连续版本使用高斯策略

### 三、Model-Based方法

- **MBPO** (Model-Based Policy Optimization)
  - 短视野模型rollout
  - 结合model-based和PPO

- **Dreamer / DreamerV2 / DreamerV3**
  - 世界模型
  - 隐空间规划

- **MuZero**
  - AlphaZero的model-based扩展
  - 学习价值、策略和动态模型

- **AlphaZero / AlphaGo Zero**
  - MCTS + 深度学习
  - 自我对弈

### 四、多智能体强化学习 (MARL)

- **MADDPG**
  - Multi-Agent DDPG
  - 中心化训练、去中心化执行

- **QMIX**
  - 价值分解网络
  - 单调性约束

- **MAPPO**
  - Multi-Agent PPO
  - 参数共享或独立策略

- **COMA**
  - Counterfactual Multi-Agent Policy Gradients

### 五、Hierarchical RL

- **Options Framework**
  - 时间抽象
  - 技能学习

- **Feudal Networks**
  - 分层策略

- **HAC** (Hierarchical Actor-Critic)

### 六、Meta-RL / Few-Shot RL

- **MAML** (Model-Agnostic Meta-Learning)
  - 元学习快速适应

- **RL²** (Fast Reinforcement Learning via Slow Reinforcement Learning)
  - RNN-based元学习

### 七、Imitation Learning

- **Behavioral Cloning**
  - 监督学习模仿

- **GAIL** (Generative Adversarial Imitation Learning)

- **SQIL** (Soft Q Imitation Learning)

### 八、Exploration策略扩展

- **UCB** (Upper Confidence Bound)
- **Thompson Sampling**
- **RND** (Random Network Distillation)
  - 基于好奇心的内在奖励
- **ICM** (Intrinsic Curiosity Module)
- **NGU** (Never Give Up)

### 九、Offline RL

- **BCQ** (Batch-Constrained Q-Learning)
- **AWAC** (Advantage-Weighted Actor-Critic)
- **Decision Transformer**

### 十、其他现代算法

- **MuZero Unplugged**
- **Agent57**
  - 结合多种探索策略
- **IMPALA**
  - 大规模分布式RL
- **A3C**
  - 异步版本的A2C
  - 虽然现在不太流行

---

## 按任务查找训练入口

| 任务 | 入口 |
| --- | --- |
| 表格方法和模型规划 | [Q-Learning、Expected SARSA、Dyna-Q](../examples/gridworld_planning.jl) |
| 离散价值学习 | [DQN](../examples/gridworld_dqn.jl)、[多种回放](../examples/gridworld_replay.jl) |
| 学习回报分布 | [QR-DQN](../examples/gridworld_quantile.jl)、[Rainbow](../examples/gridworld_rainbow.jl) |
| 固定离线数据 | [CQL 与 IQL](../examples/gridworld_offline.jl) |
| 连续动作 | [SAC 与 TD3](../examples/continuous_control.jl) |
| 离散策略优化 | [PPO](../examples/gridworld_ppo.jl) |

用 `julia --startup-file=no --project=rl rl/rl_final_test.jl` 运行模块测试。测试包含可手算目标、数值梯度、优化器更新、终止与截断处理以及回放边界。详见[训练与验证](../examples/RL_CONTROL.md)。
