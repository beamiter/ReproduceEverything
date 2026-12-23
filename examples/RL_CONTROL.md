# 八种强化学习算法的 CPU 实验

从仓库根目录运行。以下命令使用 Julia 1.12.6 和 `rl/Manifest-v1.12.toml` 中锁定的 Flux 0.16.10。实验数据在本地生成，无需下载环境、日志或预训练权重。首次编译自动微分代码可能需要几分钟。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=rl examples/gridworld_planning.jl
julia --startup-file=no --project=rl examples/gridworld_offline.jl
julia --startup-file=no --project=rl examples/gridworld_quantile.jl
julia -O0 --startup-file=no --project=rl examples/gridworld_rainbow.jl
julia --startup-file=no --project=rl examples/continuous_control.jl
julia --startup-file=no --project=rl rl/rl_final_test.jl
```

[五个示例的终端输出](../evidence/rl-control/results.txt)保留每个种子的代价、每个策略的路线统计与各项误差。浮点结果可能随编译优化级别、平台或 BLAS 实现变化。每个脚本会自动检查关键结果，失败时返回非零退出码。Rainbow 的记录使用 Julia 的 `-O0` 选项，训练 800 步。加上 `--smoke` 可运行 400 步的快速检查。

| 想解决的问题 | 算法 | 示例 |
| --- | --- | --- |
| 如何减少下一动作抽样带来的波动，或复用已观测转移？ | Expected SARSA、Dyna-Q | [表格控制](gridworld_planning.jl) |
| 训练日志中有动作从未尝试过，如何选择策略？ | 离散 CQL、离散 IQL | [固定数据集](gridworld_offline.jl) |
| 如何学习回报分布？ | Double QR-DQN | [分位数回归](gridworld_quantile.jl) |
| 如何联合训练带噪声的分布型网络与优先回放？ | Rainbow DQN | [六个组件联训](gridworld_rainbow.jl) |
| 连续动作策略学到了怎样的反馈？ | TD3、SAC | [两步调节器](continuous_control.jl) |

所有接口从 [JuliaFunRL](../rl/rl_final.jl) 导出。在仓库根目录启动 `julia --project=rl` 后执行下面两行即可使用。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
```

## 连续动作控制

训练输入采用「特征数 × 样本数」矩阵，动作按维度归一化到 [-1,1]。两个 critic 分别读取 `vcat(states, actions)`，每列输出一个标量。网络间不能共享参数，构造器会初始化 Adam 状态和独立目标网络。奖励和终止标志可使用向量、行或列。终止样本的后继会在网络前向计算前删除。时间上限截断且仍需要自举时，传入最后一个有效后继并将 `terminated` 设为假。

```julia
using Random
Random.seed!(9840)
critic() = build_mlp(3,(32,32),1)
td3 = TD3Agent(build_mlp(2,(24,),1), critic(), critic())
sac = SACAgent(build_mlp(2,(24,),2), critic(), critic(); automatic_entropy=true)
s = Float32[0.5 0.3; -1 1]
a = Float32[0.0 -0.2]
r = Float32[-0.09, -0.018]
snext = Float32[0.3 NaN; 1 NaN]
done = [false,true]
first_td3 = td3_update!(td3,s,a,r,snext,done)
first_sac = sac_update!(sac,s,a,r,snext,done)
@assert first_td3.actor_loss === nothing && first_sac.alpha > 0
u = td3_action(td3,s)
v = sac_action(sac,s; deterministic=true)
```

[TD3](../rl/td3.jl) 对 actor 原始输出应用 tanh。训练时先裁剪目标动作噪声，再把加噪后的动作限制到 [-1,1]。用两个目标 critic 的较小值做一步目标。每次都更新两个 critic，默认每两次才用更新后的第一个 critic 优化策略，并同步三个目标网络。采集用的 `td3_action(...; noise_std=...)` 和目标平滑噪声独立。

[SAC](../rl/sac.jl) 的 actor 依次输出均值和对数标准差，行数为动作维度的两倍。`sac_sample` 使用重参数化高斯采样，计算 tanh 变换后的联合对数密度。软目标在双 Q 最小值上减去 `α log π`。默认固定温度，设置 `automatic_entropy=true` 可对数参数化更新温度，默认目标熵为负的动作维数。可用 `sac_temperature` 读取当前值。两个训练函数都接受 `rng`，返回各项损失与当前批次的目标。

### 用解析控制律检查训练结果

调节器的动力学为 `y = 0.6x + 0.4u`，每一步的代价为 `y² + 0.2u²`，共两步，折扣为 0.9。第二步直接最小化该二次式得到 `u = −2x/3`，最优代价为 `0.2x²`。代回第一步得到 `u = −59x/81`。区间内两步的解析解均满足动作约束。

每个种子生成 4,096 条均匀采样的状态动作记录，两种算法使用相同的 1,000 批索引，每批 128 条。状态包含位置和阶段。评估时从 [-1,1] 的 201 个等距起点执行确定性策略，比较两步折扣代价的均值，越小越好。解析最优为 0.073568，零动作为 0.160469。SAC 训练时有熵奖励，表中评估统一只计算控制代价。

| 随机种子 | TD3 初始 | TD3 训练后 | SAC 初始 | SAC 训练后 |
| ---: | ---: | ---: | ---: | ---: |
| 9840 | 0.342997 | 0.075465 | 0.368516 | 0.074059 |
| 9841 | 0.205847 | 0.074029 | 0.342821 | 0.073891 |
| 9842 | 0.262203 | 0.074293 | 0.097716 | 0.074144 |

三次训练后的均值分别为 0.074596 和 0.074031，比解析最优高 1.40% 和 0.63%。两种方法各自都优于零动作和初始策略。这个小实验用于核对控制律，三个种子不足以判断两种算法在其他环境中的优劣。`examples/continuous_control.jl --smoke` 只跑种子 9840。

用 `julia -O0 --startup-file=no --project=rl examples/continuous_control.jl` 复测时，TD3 和 SAC 的平均代价分别为 0.074593 和 0.074030。按相同算法和种子配对，六个终值与主实验记录的最大绝对差为 0.00001746。两套设置均通过脚本中的解析下界、零动作和初始策略检查。

## 离散动作与固定数据集

其余实验共用 [4 × 4 GridWorld](gridworld_dqn.jl)，目标是 (4,4)，陷阱是 (2,2)，动作 1–4 对应上、下、左、右。按列遍历 14 个非终止起点。训练只读取观测转移，验收时才用独立广度优先搜索核对最短距离。不同示例的样本和计算量不同。

### 缺失动作下的 CQL 和 IQL

[离线训练](../rl/offline_rl.jl)接收 `Transition` 批次，多步奖励需按同一折扣预先累计，非终止样本按 `discount^n_steps` 自举。

- `cql_update!(online,target,opt,data; alpha=...,tau=...)` 在 DQN 的 Huber 损失上增加离散惩罚 `alpha * mean(logsumexp(Q(s,:)) − Q(s,a))`。用 `DQNConfig` 控制 Double 选择、折扣和 Huber 阈值。
- `iql_update!(models,target,opt,data; expectile=...,beta=...,max_weight=...,tau=...)` 中，`models` 是含 `q1,q2,value,actor` 的命名元组，`target` 是两份独立的目标 Q 网络，优化器由 `Flux.setup` 绑定到 `models`。价值网络用目标双 Q 较小值做非对称平方回归，双 Q 从下一状态的 V 自举。策略按截断的指数优势权重拟合日志动作，权重不反向传播。

示例故意移除所有「上」动作，剩下 42 条转移。使用独立的单热状态参数，把未观测动作的初始 Q 设为 2，其余设为 0。300 次全批更新后，Double DQN 在 14 个状态仍选择缺失动作，0 个起点到达。CQL 和 IQL 的贪心策略均没有选择缺失动作，14 个起点均走最短路。这里的地图允许始终向右或向下走最短路。这个构造展示缺失动作与乐观初始化的影响，不能推断任意离线数据集上的算法排序。

### QR-DQN 与 Rainbow

[QR-DQN](../rl/quantile_dqn.jl) 网络输出「分位数 × 动作 × 批次」。`quantile_dqn_update!` 在每条转移内部配对全部预测和目标分位数，按分位数中点施加不对称 Huber 损失。默认按在线均值选动作，再使用该动作的目标网络分位数。返回更新前的损失和更新后每样本的均值残差。由调用者同步目标网络。确定性网格上的每个分位数都应收敛到对应回报。使用 8 个分位数和 240 次全批更新时，14 个起点都走最短路，最大单分位数误差为 1.88 × 10⁻⁵ 以内。

[Rainbow 网络](../rl/rainbow_network.jl)以「原子 × 动作 × 批次」输出 logits，价值和优势分支各使用两层因子化 NoisyDense。对每个原子分别减去跨动作的平均优势。在线网络按期望选动作，目标网络给出该动作的分布，再做多步 C51 投影。[训练入口](../rl/rainbow.jl)每步对两网各采样一次噪声，使用重要性加权交叉熵更新参数，用更新前逐样本未加权的 KL 散度回写优先级。

- `rainbow_update!(online,target,opt,data,support; weights=...,rng=...)` 处理给定批次，返回损失和优先级。
- `rainbow_replay_update!(online,target,opt,buffer,batch_size,support; beta=...,rng=...)` 从优先回放池抽样并回写。抽样使用池内 RNG，网络噪声使用传入的 RNG。调用者通过 `hard_update!` 同步目标网络，评估时可用 `enable_noise!(online,false)` 关闭噪声。

示例从每个起点分别向四个方向连续走至多三步。遇到终点或陷阱时立即停止，三步截断时保留后继供自举。这样得到 152 条包含 1 至 3 步回报的记录。用种子 9601、51 个等距原子（范围为 [-1,1]）、批大小 32 训练 800 次，每 20 次同步目标网络。回放优先级指数为 0.6，重要性采样指数从 0.4 线性升至 1。所有槽位都被采样过。

| 关闭噪声后评估 | 最短路 | 陷阱 | 超时 | Q 平均绝对误差 | Q 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始 | 3/14 | 1 | 10 | 0.6995 | 1.0141 |
| 训练后 | 14/14 | 0 | 0 | 0.1508 | 1.5782 |

Q 误差以第一步后立即采取最优动作的解析值为参照。训练记录有时会继续沿原方向走。例如，从 (2,4) 向左一步后可以转弯避开陷阱。连续向左两步却会进入 (2,2)，折扣回报为 −0.92。两种后续策略的回报不同，贪心路线全部最短时，个别动作的估值仍可能偏差很大。评估后用 `enable_noise!(online,true)` 恢复噪声。`reset_noise!` 只重采样，保留当前开关状态。`examples/gridworld_rainbow.jl --smoke` 将训练缩短为 400 次。

### 表格规划与策略期望

[Expected SARSA](../rl/planning.jl) 使用 ε-greedy 的解析期望 `(1−ε) max Q + ε mean Q`，无需额外采样。示例设 ε 为 0.1，遍历转移表 40 轮，独立按动作概率加权复算的最大 Bellman 残差低于 10⁻⁷。14 个起点的贪心路线均为最短路。含探索的策略价值与最优贪心价值不同。

`DynaQModel(agent)` 按状态动作对记录最新的确定性后继、奖励和终止标志，终止样本的后继存为 `nothing`。`dyna_q_update!` 每观测一次先更新 Q 表，再均匀有放回抽取已记录的状态动作对进行规划。重复观测会覆盖原结果，适合确定性环境。下表按读取的转移条数统计观测次数，每轮 56 条。Dyna-Q 每次观测额外做 20 次模型更新。

| 方法 | 观测次数 | 额外规划次数 | 到达起点数 | 最短路起点数 |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 56 | 0 | 5 | 5 |
| Dyna-Q | 56 | 1,120 | 14 | 13 |
| Q-learning | 224 | 0 | 12 | 12 |
| Dyna-Q | 224 | 4,480 | 14 | 14 |

## 算法出处

| 方法 | 论文或教材 | 本仓库的实验范围 |
| --- | --- | --- |
| Expected SARSA、Dyna-Q | Sutton 与 Barto，[强化学习导论](http://incompleteideas.net/book/the-book-2nd.html)，第二版第 6.6 和 8.2 节 | ε-greedy 策略、确定性转移表 |
| TD3 | Fujimoto 等，[Addressing Function Approximation Error in Actor-Critic Methods](https://arxiv.org/abs/1802.09477) | 双 Q、延迟策略更新、目标策略平滑 |
| SAC | Haarnoja 等，[Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905) | 无独立 V 网络，支持自动温度 |
| CQL | Kumar 等，[Conservative Q-Learning for Offline Reinforcement Learning](https://arxiv.org/abs/2006.04779) | 离散动作精确求和，固定惩罚系数 |
| IQL | Kostrikov 等，[Offline Reinforcement Learning with Implicit Q-Learning](https://arxiv.org/abs/2110.06169) | 离散策略、双 Q、截断优势权重 |
| QR-DQN | Dabney 等，[Distributional Reinforcement Learning with Quantile Regression](https://arxiv.org/abs/1710.10044) | 固定分位点，可选 Double 动作选择 |
| Rainbow | Hessel 等，[Rainbow](https://arxiv.org/abs/1710.02298) | 全连接网络，在固定的网格轨迹上训练六个组件 |
