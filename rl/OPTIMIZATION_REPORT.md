# RL 代码分析与统一优化

## 结论

`rl` 原有 21 个算法文件都是可交互的 Pluto 教学 notebook。算法覆盖较全，但每个文件都重复维护环境、采样、经验回放和训练循环，而且内嵌完整 Manifest；算法正文约占总代码的五分之一。继续逐份复制修补会让实现再次分叉，因此使用 `rl_final.jl` 把可复用且可测试的算法内核统一为一个模块，并删除旧 notebook；旧实现仍可从 Git 历史查阅。

## 主要问题与修正

| 范围 | 原实现风险 | 统一实现 |
| --- | --- | --- |
| 全部训练循环 | 环境交互可能无上限运行，导入 notebook 即可能开始长训练 | 核心模块只定义算法，不产生导入副作用；训练入口可自行设置 episode step 上限 |
| DQN 系列 | 多处写死 4 个动作；回放使用 `Any`；epsilon、target sync 和损失定义不一致 | 动作数来自模型/配置；类型稳定的环形回放；统一线性 epsilon、Huber loss、hard/Polyak target update；Round 54：导出 `td_errors`；Round 75：`exponential_epsilon_schedule` |
| Double/Dueling/PER/N-step | 各文件各自复制 batch 与 target 逻辑，终止状态和 n-step 折扣容易漂移 | `dqn_targets` 统一处理 Double Q、terminal mask 和逐样本 `n_steps`；PER 返回归一化 IS 权重 |
| Distributional DQN | C51 投影边界与整数 atom 落点容易丢失概率质量 | 严格检查等距 support 和输入分布，并显式处理 `lower == upper` |
| Noisy DQN | 噪声层与普通 Dense 混杂，评估阶段行为不明确 | Factorized Gaussian `NoisyDense`，支持显式重采样和关闭噪声 |
| REINFORCE/A2C/PPO | 常量 advantage 标准化可能除零；log-softmax/entropy 重复且数值路径不统一 | 稳定的 advantage RMS 标准化；共享 log-probability、entropy、GAE；PPO 同时返回 KL 和 clip fraction；Round 45：GAE 区分 truncation / termination，并提供 `explained_variance`；Round 65：导出 `approximate_kl` / `policy_clip_fraction`；Round 88：`n_step_returns`；Round 97：`importance_sampling_ratio`；Round 106：`clipped_importance_ratio` |
| Retrace/ACER | ACER 只保存所选动作的 behavior probability，无法正确计算全动作 bias correction | `acer_loss` 要求完整 behavior-policy 概率矩阵，实现截断 IS、全动作 correction、熵和平均策略 KL |
| DDPG | OU 噪声按标量生成，多维动作共享同一噪声 | `OUNoise` 按动作维度维护状态；actor/critic loss 与 target 计算独立可测 |
| TRPO | 更新时替换模型对象会让优化器或其他引用失效；共轭梯度边界保护不足 | 提供不替换模型的 CG 与回溯线搜索数值内核，检查有限值、约束和退化分母 |
| DPO/GRPO | 偏好差值与组内 reward 相同时容易产生不稳定结果 | DPO 使用稳定 `logsigmoid`；GRPO 共用零方差安全的组内标准化 |

## 已删除旧文件映射

| 原文件 | `rl_final.jl` 对应实现 |
| --- | --- |
| `q_learning.jl`, `sarsa.jl` | `GridWorld`, `TabularAgent`, `q_learning_update!`, `sarsa_update!` |
| `dqn.jl`, `double_dqn.jl`, `warm_start_dqn.jl` | `ReplayBuffer`, `prefill!`, `DQNConfig`, `dqn_targets`, `dqn_update!` |
| `dueling_dqn.jl`, `dueling_double_dqn.jl` | `DuelingNetwork` + Double-Q target |
| `per_dueling_double_dqn.jl` | `PrioritizedReplayBuffer`, `update_priorities!`, weighted Huber loss |
| `nstep_dqn.jl` | `NStepAccumulator` + per-transition n-step discount |
| `distributional_dqn.jl` | `c51_expected_values`, `c51_projection`, `c51_loss` |
| `noisy_dqn.jl` | `NoisyDense`, `reset_noise!`, `enable_noise!` |
| `policy_gradient.jl`, `reinforce.jl` | `discounted_returns`, `reinforce_loss` |
| `a2c.jl` | `ActorCriticNetwork`, `generalized_advantages`, `actor_critic_loss` |
| `ppo.jl` | `ppo_loss` |
| `retrace.jl`, `acer.jl` | `retrace_targets`, `acer_loss` |
| `ddpg.jl` | `OUNoise`, `ddpg_targets`, actor/critic losses |
| `trpo.jl` | `conjugate_gradient`, `backtracking_line_search` |
| `dpo.jl`, `grpo.jl` | `dpo_loss`, `grpo_advantages`, `grpo_loss` |

## 使用方式

在 `rl` 目录执行：

```bash
julia --project=. rl_final_test.jl
```

在代码中加载：

```julia
include("rl_final.jl")
using .JuliaFunRL
```

`rl_final_test.jl` 对上述每类算法分别验证状态转移、target 数值、概率质量、损失有限性、网络维度、回放边界和数值优化工具。
