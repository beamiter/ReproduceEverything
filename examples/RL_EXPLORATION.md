# 从回报分布到探索决策

这六个 CPU 实验展示十种强化学习、探索和模仿学习方法。若只想跑一个快速示例，先试五步延迟奖励。要观察真实的神经网络更新，可从离散 BCQ 或连续 PPO 开始。

| 问题 | 方法 | 可运行脚本 |
| --- | --- | --- |
| 连续动作如何计算新旧策略的概率比？ | 连续动作 PPO | [两步调节器](continuous_ppo.jl) |
| 按平均回报或最低 20% 的平均回报决策会怎样？ | IQN | [固定回报与随机回报](iqn.jl) |
| 如何限制从未在日志中出现的动作？ | 行为克隆 BC、离散 BCQ | [固定模型切换阈值](gridworld_bcq.jl) |
| 最后一步的奖励如何传回起点？ | SARSA(λ)、Watkins Q(λ) | [五步延迟奖励](delayed_credit.jl) |
| 只看到所选动作的奖励，如何继续探索？ | UCB1、Thompson Sampling、EXP3 | [四臂老虎机](bandit_exploration.jl) |
| 如何给新观察到的状态提供内在奖励？ | 随机网络蒸馏 RND | [预测误差与访问次数](rnd_novelty.jl) |

## 复现

从仓库根目录运行，采用 Julia 1.12.6、Flux 0.16.10 和现有的 [RL 环境](../rl/Project.toml)。首次实例化需要获取依赖。后续训练数据由脚本生成，无需外部数据或预训练权重。Julia 首次编译自动微分代码可能耗时数分钟。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/delayed_credit.jl
julia -O0 --startup-file=no --project=rl examples/bandit_exploration.jl
julia -O0 --startup-file=no --project=rl examples/rnd_novelty.jl
julia -O0 --startup-file=no --project=rl examples/gridworld_bcq.jl
julia -O0 --startup-file=no --project=rl examples/iqn.jl
julia -O0 --startup-file=no --project=rl examples/continuous_ppo.jl
julia -O0 --startup-file=no --project=rl scripts/test_entry.jl rl/rl_final_test.jl
```

[实测输出](../evidence/rl-exploration/results.txt)按脚本列出原始数值。浮点结果可能随平台、BLAS 和编译选项变化。每个脚本有自己的断言。模型训练和评估均在 CPU 上完成。

在 Julia 会话中可直接加载 [JuliaFunRL](../rl/rl_final.jl)，例如下面的代码将终点的奖励传播到前一个状态。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
agent = TabularAgent(Int; n_actions=2, learning_rate=1, discount=0.5)
trajectory = TraceControl(agent; lambda=0.75)
sarsa_lambda_update!(trajectory, 1, 1, 0, 2, 2, false)
sarsa_lambda_update!(trajectory, 2, 2, 4, nothing, nothing, true)
@assert agent.q[1][1] == 1.5 && isempty(trajectory.traces)
```

## 连续 PPO 的概率比

[连续 PPO](../rl/continuous_ppo.jl) 使用 `model=(actor=..., value=...)`。actor 输出前半部分是均值，后半部分是对数标准差，采样时截到 [−20, 2]。value 每列输出一个标量。动作经过 tanh 压缩到 [−1, 1]。

1. 调用 `draw = continuous_ppo_sample(model, states; rng)`。执行 `draw.actions` 并保存 `draw.pre_tanh`、`draw.logprobs`、`draw.values`。即便 Float32 动作已经舍入到边界，原始样本仍可用于计算密度。
2. 从本轮轨迹计算回报和优势。每次重复使用同一批数据时，`continuous_ppo_logprobs` 都在原始样本上计算新策略密度，包括 tanh 雅可比修正。旧样本保持固定。
3. 用 `Flux.setup` 在整个模型上创建优化器状态，再调用 `continuous_ppo_update!(model, opt, states, draw.pre_tanh, draw.logprobs, draw.values, returns, advantages; rng)`。状态和原始动作可按「特征 × 样本」或「特征 × 时间 × 轨迹」排列。用 `valid` 排除填充位置。启用熵奖励时，更新函数会另外采样。
4. 每遍训练前打乱样本。可以从更新报告读取策略裁剪比例、价值损失、全局梯度范数和近似 KL。KL 超过阈值时跳过后续轮次，保留已完成的更新。评估时使用 `deterministic=true`。

[两步调节器的解析解](RL_CONTROL.md#用解析控制律检查训练结果)给出的最优平均代价是 0.073568。每个种子的初始确定性策略都输出零动作，训练从第一步就加入高斯噪声。共训练 48 轮，每轮按当前策略采集 128 条完整轨迹，共 6,144 条轨迹、12,288 条转移。每轮最多训练 3 遍，批大小 128，KL 阈值 0.03。评估使用 201 个等距起点，代价越低越好。

| 种子 | 参数更新次数 | 初始代价 | 训练后代价 |
| ---: | ---: | ---: | ---: |
| 9840 | 288 | 0.160469 | 0.074067 |
| 9841 | 286 | 0.160469 | 0.074228 |
| 9842 | 288 | 0.160469 | 0.073979 |

三次均值为 0.074091，较解析最优高 0.71%。脚本加 `--smoke` 仅运行第一个种子。前一组 SAC 和 TD3 使用固定回放数据，数据来源和训练预算均与本实验不同。

## IQN 的分位点与风险偏好

[隐式分位数网络](../rl/iqn.jl)用余弦嵌入表示分位点。调用 `model(states, taus)` 得到「分位点 × 动作 × 样本」张量。传入向量时各状态共用一组分位点，传入矩阵时每列对应一个状态。`iqn_update!` 独立抽取用于当前预测、在线选动作、目标网络估值的分位点，按逐样本步数计算折扣。训练器在梯度之外构造目标，由调用者同步目标网络。

初始状态有两个动作。第一个动作立即获得 0.1。第二个动作先获得 0，下一步以 25% 的概率获得 −1，以 75% 的概率获得 1，折扣为 0.9。第二阶段的两个动作等价。枚举 16 条转移可以精确表示这组经验概率。

对同一模型调用两次 `iqn_values`，分别用 256 个等距中点近似整个分布与最低 20% 的平均回报。按期望决策时，等待一步的价值是 0.45。只看最低 20% 的平均回报时，等待一步的价值是 −0.9。两次评估只改变积分区间。网络给出的分位点可能交叉，这个实验只核对两种积分得到的估值和决策。

示例用种子 9891，隐藏层宽度 32，余弦项数 8。每次更新为当前预测和目标估值各抽 12 个分位点，在线选动作另抽 16 个。Huber 阈值为 0.05。共训练 500 次，每 20 次同步目标网络。Adam 学习率在第 1、251、401 步分别设为 0.005、0.001、0.0003。

| 积分区间 | 立即领取估计 | 等待估计 | 立即领取解析值 | 等待解析值 | 选择 |
| --- | ---: | ---: | ---: | ---: | --- |
| 整个分布 | 0.09898 | 0.43474 | 0.10 | 0.45 | 等待 |
| 最低 20% | 0.09406 | −0.85756 | 0.10 | −0.90 | 立即领取 |

四项估计的最大绝对误差约为 0.04244。脚本要求两个动作选择均正确，且各估计的绝对误差均小于 0.06。

## 日志中从未出现过的动作

[行为克隆](../rl/bcq.jl)将动作视为类别标签。`bc_update!(policy, opt, states, actions)` 最小化分类交叉熵，不需要奖励和后继状态。`bc_actions` 返回每列概率最高的动作。

离散 BCQ 的 `models=(q=..., behavior=...)` 包含独立的 Q 网络和行为网络。`target=deepcopy(models.q)`，优化器绑定到 `models`。对每个状态，`bcq_actions(q, logits; threshold=θ)` 只允许满足下式的动作参与 Q 值比较。

```math
p_{\mathrm{behavior}}(a\mid s) \geq \theta \max_b p_{\mathrm{behavior}}(b\mid s)
```

`bcq_update!` 在后继状态按上述规则用在线 Q 选动作，由目标 Q 评估该动作。损失包括 Huber TD 损失、交叉熵和行为 logits 的平方正则项。更新后按 `tau` 同步目标 Q。终止列跳过后继网络，非终止列使用 `discount^n_steps`。

在 4 × 4 网格的每个非终止状态，训练日志中上、下、左、右分别出现 0、2、1、1 次。共 56 条记录。初始向上动作的 Q 值故意设为 2。BC 和 BCQ 各做 300 次全批更新。BCQ 训练阈值为 0.3，下面三行 BCQ 使用完全相同的训练参数。

| 策略 | 选择未记录动作的状态数 | 到达目标的起点数 | 走最短路的起点数 |
| --- | ---: | ---: | ---: |
| BC | 0 | 3 | 3 |
| BCQ，θ = 0 | 14 | 0 | 0 |
| BCQ，θ = 0.3 | 0 | 14 | 14 |
| BCQ，θ = 1 | 0 | 3 | 3 |

阈值为 0 时，乐观初始化的未记录动作始终胜出。阈值为 1 时只能选出现频率最高的向下动作。在这张地图中，向右和向下足以走最短路。换一份日志或地图就可能改变结论。

## 延迟奖励与资格迹

[两种资格迹方法](../rl/traces.jl)使用同一个 `TabularAgent` 接口。每条轨迹创建一个 `TraceControl`，每次访问累加当前状态动作对的资格迹，将本步 TD 误差按各对的权重传播，再按 γλ 衰减。终止时省略自举，时间截断时保留自举。两者都会清空资格迹。手动放弃一条轨迹时可调用 `reset!(control)`，已学的 Q 表保持不变。

- `sarsa_lambda_update!` 使用后继行为动作的价值。若发生时间截断，仍需给出用于自举的后继动作。
- `watkins_q_lambda_update!` 使用后继最大 Q。若行为选择了非贪心动作，完成本步更新后立即清空历史资格迹。是否贪心由更新前的 Q 表确定，所有并列最大动作都算贪心。

示例路径共五步，只有最后一步给出奖励 1，γ = 0.9，学习率为 1。沿贪心路线走一遍，起点的 Q 应为 (γλ)⁴。λ 为 0、0.5、1 时，分别得到 0、0.041006 和 0.656100。若在第三个状态选择初始 Q 为 −1 的非贪心动作，λ 为 1 时 SARSA 仍将回报传到起点，Watkins 的前两个状态保留 0。

## 三种探索策略的配对实验

[多臂老虎机](../rl/bandits.jl)每轮先用 `arm = select_action(bandit; rng)` 选择动作，观察奖励后立即调用 `bandit_update!(bandit, arm, reward)`，然后再决策。

| 策略 | 输入与更新 |
| --- | --- |
| `UCB1(k)` | 各臂先拉一次，再比较置信上界，即经验均值加上探索项 √(2 log t / n)。t 是总次数，n 是该臂次数。奖励范围 [0,1]。 |
| `BernoulliThompson(k)` | 各臂从 Beta(1,1) 开始。只接受 0 或 1，每次选择前从各自后验抽取成功率。 |
| `EXP3(k; gamma=0.1)` | 指数权重混入均匀探索。按当时抽中该臂的概率校正奖励，奖励范围 [0,1]。可用 `bandit_probabilities` 查看完整概率。 |

四个臂的真实成功率固定为 0.10、0.30、0.55、0.80。每次试验先生成每一步各臂可能获得的奖励，所有策略共用这份数据，更新时只能读取自己所选动作的奖励。环境与策略用独立随机数流。每次选 1,000 步，共 100 次配对试验。累计伪遗憾是每步最优臂成功率与所选臂成功率差的总和，越低越好。始终均匀随机选择时，其数学期望为 362.5。

| 方法 | 平均每步奖励 | 最优臂选择率 | 平均累计伪遗憾 |
| --- | ---: | ---: | ---: |
| UCB1 | 0.74368 | 84.833% | 56.6840 |
| Thompson Sampling | 0.78768 | 96.600% | 12.5445 |
| EXP3 | 0.70512 | 76.193% | 94.1150 |

这里只评估固定概率的伯努利环境。EXP3 面向的对抗性奖励序列需要另外评估。

## 随机网络蒸馏

[RND](../rl/rnd.jl)用固定随机网络产生目标特征，仅更新预测器。分别用 `rnd_bonus` 查看当前误差、用 `rnd_update!(predictor, target, opt, observations)` 执行一步训练。返回的 `bonus` 是更新前每列的特征均方误差。优化器只绑定预测器。目标网络应保持确定性且没有会变化的前向状态。调用方决定如何缩放内在奖励，以及如何与环境奖励相加。

四个状态用独立单热特征编码。目标是八维随机符号，预测器初始为零。单样本梯度下降的学习率为 0.4，每次访问将残差乘以 1 − 2 × 0.4 / 8 = 0.9。访问 0、1、5、20 次后，对应的预测误差为 1、0.81、0.348678、0.014781，与解析值的最大绝对差小于 2 × 10⁻⁸。这里的解析衰减依赖单热输入和线性预测器。在共享特征网络中，对一个状态的学习也会改变其他状态的预测。

## 延伸阅读

- [PPO](https://arxiv.org/abs/1707.06347) 给出裁剪代理目标。连续控制示例在此基础上处理 tanh 变换和动作边界。
- [Implicit Quantile Networks](https://arxiv.org/abs/1806.06923) 介绍分位点嵌入与风险敏感决策。
- [Benchmarking Batch Deep Reinforcement Learning Algorithms](https://arxiv.org/abs/1910.01708) 说明离散 BCQ 的相对概率筛选。
- Sutton 与 Barto 的[《强化学习导论》](http://incompleteideas.net/book/the-book-2nd.html)第二版第 2 章与第 12 章分别介绍多臂老虎机和资格迹。
- [A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038) 介绍伯努利奖励的后验采样。[The Nonstochastic Multiarmed Bandit Problem](https://doi.org/10.1137/S0097539701398375) 给出 EXP3 更新。
- [Exploration by Random Network Distillation](https://arxiv.org/abs/1810.12894) 介绍预测误差产生的探索奖励。
