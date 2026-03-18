# Reinforcement Learning in Julia (Pluto Notebooks)

Julia + Flux 实现的强化学习算法集合，以 Pluto notebook 形式呈现，便于交互式学习与实验。

## 依赖

```julia
Flux, Zygote, Optimisers
ReinforcementLearningBase, ReinforcementLearningEnvironments
Distributions, DataStructures, Statistics, LinearAlgebra
Plots, PlutoUI, Random, ForwardDiff, IntervalSets
```

## 已实现算法

### 1. 经典表格型方法

| 文件 | 算法 | 环境 | 要点 |
|------|------|------|------|
| `sarsa.jl` | SARSA | SimpleGridWorld | on-policy TD，ε-greedy |
| `q_learning.jl` | Q-Learning | SimpleGridWorld | off-policy TD，Bellman最优 |

### 2. DQN 系列（值函数近似）

| 文件 | 算法 | 环境 | 核心改进 |
|------|------|------|---------|
| `dqn.jl` | DQN | SimpleGridWorld | 经验回放 + 目标网络 |
| `double_dqn.jl` | Double DQN | SimpleGridWorld | 解耦动作选择与评估，减少过估计 |
| `dueling_dqn.jl` | Dueling DQN | SimpleGridWorld | V(s) + A(s,a) 分离网络结构 |
| `dueling_double_dqn.jl` | Dueling Double DQN | SimpleGridWorld | Double + Dueling 组合 |
| `noisy_dqn.jl` | Noisy DQN | SimpleGridWorld | NoisyLinear 参数噪声探索 |
| `nstep_dqn.jl` | N-step DQN | SimpleGridWorld | N步回报，`NStepBufferWrapper` |
| `distributional_dqn.jl` | Distributional DQN (C51) | SimpleGridWorld | 学习回报分布而非期望值 |
| `per_dueling_double_dqn.jl` | PER + D3QN | SimpleGridWorld | 优先经验回放 + Dueling + Double |
| `warm_start_dqn.jl` | Warm Start DQN | SimpleGridWorld | 预填充经验缓冲区加速冷启动 |

### 3. 策略梯度方法

| 文件 | 算法 | 环境 | 要点 |
|------|------|------|------|
| `policy_gradient.jl` | Vanilla PG | CartPole | Monte Carlo 回报，`compute_returns` |
| `reinforce.jl` | REINFORCE | CartPole | 带 baseline 的 MC 策略梯度 |
| `a2c.jl` | A2C | CartPole | Actor-Critic，共享网络 `ACNetwork` |
| `ppo_v1.jl` | PPO v1 | CartPole | clip 目标函数，正交初始化 |
| `ppo.jl` | PPO | CartPole | GAE + entropy bonus，`ReinforcementLearningEnvironments` |
| `trpo.jl` | TRPO | CartPole | 共轭梯度 + 线搜索，GAE，KL 约束 |

### 4. Off-Policy Actor-Critic

| 文件 | 算法 | 环境 | 要点 |
|------|------|------|------|
| `ddpg.jl` | DDPG | Pendulum | OU 噪声，Actor/Critic 目标网络软更新 |
| `acer.jl` | ACER | CartPole | 重要性截断 c=10，平均网络，off-policy AC |
| `retrace.jl` | Retrace(λ) | CartPole | 多步离策略修正，`RetraceAgent` |

## 环境说明

- **SimpleGridWorld**：自定义 4×4 网格，含目标格与陷阱格，离散动作（↑↓←→）
- **CartPole**：`ReinforcementLearningEnvironments` 提供，离散动作经典控制
- **Pendulum**：`ReinforcementLearningEnvironments` 提供，连续动作控制

## 代码结构约定

每个 notebook 通常包含以下部分：

1. **环境定义** — `mutable struct Env` + `reset!` + `step!`
2. **网络结构** — Flux `Chain` 或自定义 `struct`
3. **Agent 定义** — `mutable struct Agent`，含网络、优化器、缓冲区
4. **核心函数** — `get_action`、`update!`
5. **训练循环** — episode 迭代，记录 reward
6. **可视化** — `Plots` 绘制学习曲线或动画
