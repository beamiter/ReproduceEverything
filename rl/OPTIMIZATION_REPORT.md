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

## Batch H：梯度与回合边界修正

- **ACER 策略梯度**：`acer_loss` 曾对截断比率 `min(c, ρ)`、偏差修正权重 `[1 − c/ρ(a)]₊` 以及期望里的 `π(a)` 一并求导，主项梯度被乘上 `(1 + log π(a))`；`π(a) < 1/e` 时更新方向反转（4 动作均匀策略、优势为 +1 时所选 logit 的梯度为 +0.29，正确值为 −0.75）。现按 Wang et al. (2017) / OpenAI baselines 只对 `log π` 求导，损失数值不变；测试与解析参考梯度逐项比较。
- **DDPG / Retrace 目标**：`ddpg_targets` 逐元素计算，critic 的 `(1, batch)` 输出不再被广播成 `batch × batch` 矩阵（此前与 `ddpg_critic_loss` 组合时抛 `DimensionMismatch`）。终止步的 bootstrap 在算术前屏蔽（与 Round 134 的 DQN/GAE 一致），NaN/Inf 终止状态值不再污染目标。`retrace_targets` 同样屏蔽终止值，并增加 `truncated`：时间截断仍从 `next_state_values` bootstrap，但切断 trace，不把下一回合串入。
- **N-step 时间截断**：`push!(accumulator, transition; truncated=true)` 把剩余较短窗口作为非终止转移输出并清空队列。此前无法表达截断，残留转移会与下一回合拼接（例：state 1 → next_state 11，`n_steps = 3`）。

## 优势标准化的数值稳定性

`normalize_advantages` 先减去上下界中点，再按偏移的最大幅值缩放并中心化，避免大偏移下相邻浮点数的差异丢失。此前 `Float32[-1e30, 1e30]` 和 `Float64[-1e300, 1e300]` 的方差溢出后返回全零，导致策略梯度被丢弃。常数 `fill(0.1f0, 1000)` 也曾因均值舍入变成全 +1。现在这两类输入分别返回标准化的 ±1 和全零。非有限优势与非有限 epsilon 会抛出 `ArgumentError`，避免把无效训练数据静默转换成零。

补充回归覆盖 `Float32[1f8, nextfloat(1f8)]`、Float64 相邻数、矩阵形状与整数极值。整数输入先浮点化，避免 `abs(typemin(Int))` 溢出。标准差与 epsilon 的比较保留原始单位。

## Batch M 的 N-step 回放及目标精度

批量 `n_step_returns` 与流式 `NStepAccumulator` 现在用 Float64 计算折扣
和奖励项，并保留求和的多个浮点余项，最后才写入 Float32 reward/return。
原先 `[floatmax(Float32), 1, -floatmax(Float32)]` 的三步奖励会变成 0；
两个最大值再减一个最大值则会先溢出为 Inf。多层抵消
`[m, 1e20, 1, -m, -1e20]` 也保留最终奖励 1。折扣不再先按 Float32
下溢再乘奖励，例如 `0.5^150 * floatmax(Float32)` 保留约 2.38e-7。

流式窗口在提交之前先计算全部待输出转移。任一窗口的最终 Float32 reward
无法表示时，队列保持原样，调用方可以纠正末步后重试。该保证覆盖终止和
时间截断的整组尾窗口，避免先输出一个成功窗口后，后续失败留下半清空队列。
Transition 构造器同时拒绝转换成 Float32 后溢出的 reward，累加器也会在
入队前拒绝绕过外层构造器产生的非有限 reward。

批量 N-step 只读取实际参与 bootstrap 的值。终止、零折扣、长度不足的
尾窗口和未选中的向量位置无需有效 bootstrap；形状仍会校验。原有终止/
时间截断以及窗口实际步数约定保持不变。

DQN 目标按 transition 扁平化 rewards、terminated 和 n_steps，避免
`1×batch` 数组与向量广播成 `batch×batch`。每条转移仍返回一个目标，
Double DQN 与终止屏蔽保持兼容。折扣与 Q 值先在较宽类型中相乘，必要时将
折扣幂与 Q 幅值合并到 log 空间，避免折扣自身的下溢吞掉有效 bootstrap。
例如 Float64 最大 Q 值乘 `0.5^1075` 仍约为 4.44e-16。
DQN 输出保留 target Q 数组原有的共同浮点类型，N-step reward/return
继续采用原有 Float32 约定。

旧实现的第一组定向测试有八项缺陷断言失败、一项已有校验通过，另三个
DQN 布局/下溢断言全部失败。新增回归覆盖批量/流式结果一致性、多个尺度
抵消、较晚尾窗口失败后的事务性、长折扣、无效和未使用的 bootstrap、
Float32/Float64 输出类型及 Double DQN 的 row-batch 输入。

折扣乘积及 log 回退仍受浮点舍入影响。本轮验证为 CPU 模块和回放 benchmark，
未执行完整训练或 GPU。

最终完整 RL CPU 模块测试 330/330 通过，本轮新增 64 条断言。
现有 replay benchmark 的 smoke 校验通过，固定随机种子的采样索引一致，
归一化重要性权重在 rtol=1e-6 内匹配参考实现。

## DQN 端到端批形状复核

`gather_actions`、`td_errors`、`dqn_loss` 和训练入口现在按列主序将
actions、targets 和 weights 转成每转移一个元素的批向量。向量、1×batch
行矩阵和 batch×1 列矩阵使用相同的语义，不再因广播得到 batch×batch
残差。gather/TD residual 的输出始终是批向量。训练入口也接受以行矩阵
保存的 Transition 批次。target 的原有 Float32 有限性约定保持不变。

旧 weighted Huber 将行 weights 与向量 errors 广播后，会计算损失总和并
忽略各样本的相对权重。原 errors=[1,3]、weights=[1 0] 的正确结果是 0.5，
旧结果是 3。现在先按最大权重缩放再归一，并在与逐样本损失相乘前完成
归一，避免有限 Float32/Float64 大权重的和或乘积溢出。

Huber 使用等价公式，令 q=min(abs(error),delta)，损失为
q*(abs(error)-q/2)。这避免了计算不应使用的巨大平方项。旧实现对
Float32 最大有限误差的前向损失可有限，但 Zygote 梯度会出现 NaN；
新梯度正确为 1。工作类型至少为 Float64，接近最大值的均值另按共同尺度
计算，稳定尺度与舍入修正不改变加权 Huber 的反传系数。

DQN 的 n_steps 现在只接受正的非 Boolean 整数，明确拒绝小数、1.0 这样的
浮点计数和 Boolean。actions 同样要求非 Boolean 整数索引。合法整数调用
及模型训练接口保持兼容。

可在仓库根目录使用 `julia --project=rl` 执行下例。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
q = Float32[1 4; 2 8]
loss, residuals = dqn_loss(q, [2 1], Float32[1 2]; weights=Float32[1 0])
@assert loss == 0.5
@assert residuals == Float32[1,2]
```

新回归除形状等价性外，还检查 Zygote 梯度与解析值一致，包含零误差、
Float32/Float64 极大值和不同权重。真实 `dqn_update!` 使用相同初始 Dense
参数及 SGD，对比向量、行 weights 和整批行 Transition 的损失、返回 TD
residual 和更新后参数，三者一致。旧版十条定向回归有九条失败，另一次
DQN loss 因错误残差形状报维度错误。

本次端到端复核新增 60 条断言，完整 RL CPU 模块测试 390/390 通过。
replay benchmark smoke 的固定索引与权重参考检查通过。未执行 GPU 或完整训练。
