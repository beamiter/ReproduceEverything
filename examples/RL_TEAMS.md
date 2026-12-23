# 多智能体协作、模仿学习与模型规划

这组六个 CPU 实验覆盖 11 种算法或训练方法。每个实验给出可独立核对的量，例如联合动作的最优性、专家轨迹的完整匹配概率，或由解析公式算出的策略概率。所有接口从 [JuliaFunRL](../rl/rl_final.jl) 导出。

| 实验 | 训练方法 | 主要问题 |
| --- | --- | --- |
| [双智能体协作](cooperative_control.jl) | VDN、QMIX | 各自看局部观测，能否一起选到价值最大的联合动作？ |
| [从专家轨迹学习](imitation.jl) | Soft Q-Learning、SQIL、GAIL | 环境奖励为零时，如何从示范中学习动作序列？ |
| [两状态决策](discrete_actor_critic.jl) | 离散 SAC、离散 AWAC | 行为数据的动作频数怎样影响最终策略？ |
| [日志动作以外的估值](td3_bc.jl) | TD3+BC | critic 在日志上完全准确时，策略为何仍可能出错？ |
| [动力学变化](curiosity.jl) | ICM | 熟悉与反向运动产生的内在奖励相差多少？ |
| [确定性网格规划](gridworld_sweeping.jl) | 表格 Double Q-Learning、优先扫描 | 同一组转移按不同顺序更新，会影响哪些起点？ |

## 运行方法

从仓库根目录运行。实测使用 Julia 1.12.6、Flux 0.16.10、单线程 CPU 和已有的 [RL 环境](../rl/Project.toml)。首次安装需要获取依赖，实验数据均由脚本生成。首次编译自动微分代码通常比运行小型计算本身耗时更长。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/cooperative_control.jl
julia -O0 --startup-file=no --project=rl examples/imitation.jl
julia -O0 --startup-file=no --project=rl examples/discrete_actor_critic.jl
julia -O0 --startup-file=no --project=rl examples/td3_bc.jl
julia -O0 --startup-file=no --project=rl examples/curiosity.jl
julia -O0 --startup-file=no --project=rl examples/gridworld_sweeping.jl
julia -O0 --startup-file=no --project=rl scripts/test_entry.jl rl/rl_final_test.jl
```

[逐项输出](../evidence/rl-teams/results.txt)记录了六个实验的运行命令和评估结果。每个示例内有断言。平台、编译选项和 BLAS 可能影响浮点末位。以下结果来自小型受控问题，不能直接外推到大规模任务。

## 双智能体如何分散执行

[VDN 与 QMIX](../rl/value_decomposition.jl) 使用共享的前馈局部网络。它逐列计算动作价值，执行时不读取另一名智能体的观测或全局状态。训练时混合器把选中动作的局部价值组合成团队价值。VDN 求和，QMIX 由全局状态生成两层非负权重和不受约束的偏置，中间使用单调 ELU。这种单调性保证逐个最大化局部价值也能达到所学团队价值的最大值。

| 输入 | 形状 |
| --- | --- |
| `observations` | 局部特征数 × 智能体数 × 批大小 |
| `actions` | 智能体数 × 批大小，每个元素为从 1 开始的动作编号 |
| `states` | 全局特征数 × 批大小 |
| `rewards`、`terminated` | 每个团队样本各一个共享奖励和终止标志 |

下面的最小例子可在 `julia --project=rl` 中直接运行。局部观测决定动作，训练态的全局信息只传给混合器。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
using Flux, Random

obs = reshape(Float32[1 0; 0 1], 2, 2, 1)
global_state = ones(Float32, 3, 1)
local_net = Dense(Float32[2 0; 0 3], false)
model = (agent=local_net, mixer=QMIXMixer(2,3; rng=MersenneTwister(99)))
chosen = decentralized_actions(model.agent, obs)
@assert vec(chosen) == [1,2]
joint(a,b) = only(joint_action_values(model, obs, reshape([a,b],2,1), global_state))
@assert joint(1,2) == maximum(joint(a,b) for a in 1:2, b in 1:2)
```

使用 `target=deepcopy(model)` 和 `opt=Flux.setup(Adam(0.001),model)` 初始化目标模型与优化器。调用 `value_decomposition_update!` 同时更新局部网络和混合器。默认使用在线网络选择后继动作，目标网络和目标混合器估值。可传入 `n_steps` 和样本权重。终止样本的后继在前向计算前删除。目标网络由调用端使用 `hard_update!` 或 `polyak_update!` 同步。

### 为什么动作都选对了，估值还有差距

两名智能体各自观察一个二值信号和当前阶段，目标是准确报告信号。第一阶段正确作答的贡献分别为 0.75、0.25，第二阶段交换信号和权重。两人的局部网络相同，输入不含身份编号。第二阶段的最大奖励恒为 1，所以第一阶段任意动作的最优 Q 等于即时奖励加 0.9。

实验枚举 8 个全局状态、每个状态 4 个联合动作。两种方法各做 300 次全批更新，每 10 步同步一次目标网络，Adam 学习率在第 1、101、201 步分别为 0.025、0.005、0.001。QMIX 的混合隐藏层宽度为 4，种子为 9919。

| 方法 | 两人均答对的状态 | 分散选动作与穷举最大值的最大差 | 32 项 Q 平均绝对误差 |
| --- | ---: | ---: | ---: |
| VDN | 8/8 | 0 | 0.125030 |
| QMIX | 8/8 | 0 | 0.012900 |

第二列按任务真值统计。第三列比较同一个模型的两种选动作方式。最后一列才是与解析最优 Q 的误差。

这个 VDN 的误差有一个可手算的下界。交换两人的信号和动作，求和结果不变。若恰好一人正确，交换后真值相差 0.5。32 条记录中有 16 条符合条件，形成 8 对。每对的绝对误差之和至少为 0.5，故全表平均绝对误差至少为 8 × 0.5 / 32 = 0.125。这个限制依赖局部网络共享且没有角色编号。

## 从没有环境奖励的示范中学习

[Soft Q、SQIL 与 GAIL](../rl/imitation.jl) 处理离散动作。示例用 Soft Q-Learning 更新 SQIL 的价值网络，分别评估 SQIL 和 GAIL 在两步决策树中复现专家动作的概率。专家先选动作 2，再选动作 1。两条分支的环境奖励均为零。专家提供 64 条完整轨迹，学习者每轮重新采集 64 条轨迹，共 240 轮，折扣为 0.9。

- `soft_q_targets` 计算温度 T 下的软价值 `T log Σ exp(Q/T)`，先减去最大 Q 再指数化。`soft_q_update!` 用一半均方 TD 误差更新在线网络并同步目标网络。多步样本的目标是传入的累计奖励加上末端的折扣软价值。若需要中间各步的熵奖励，调用者必须在累计时计入。
- `sqil_batch` 将等量的单步专家转移和学习者转移分别赋予奖励 1 和 0。若两者恰好有相同的状态动作对，仍保留两条记录。`sqil_update!` 对合并数据调用 Soft Q 更新。示例温度为 0.1，目标混合系数为 0.2。
- `gail_update!` 使用两个独立网络。判别器以相同类别权重区分专家与学习者，用更新后的专家概率 D 生成 `−log(1−D)` 奖励。按回合计算回报后，以带熵正则的 REINFORCE 更新策略。示例的熵系数为 0.01。学习者输入须按时间顺序包含完整的当前策略轨迹，下一次更新前需重新采集。

初始策略完整复现两步动作的概率为 0.25。训练后 SQIL 为 **0.993227**，GAIL 为 **0.990859**。这里直接相乘的是起点选择动作 2 的概率和到达对应分支后选择动作 1 的条件概率，因此没有评估采样误差。

## 同一份日志，离散 SAC 和 AWAC 为什么选择不同

[两种离散 actor-critic](../rl/discrete_actor_critic.jl) 使用 `models=(q1=...,q2=...,actor=...)`、`target=deepcopy((;models.q1,models.q2))` 和绑定整个 `models` 的优化器。每个网络输出「动作数 × 样本数」矩阵。对每个动作先取两个 critic 中较小的 Q，再按当前策略精确求期望。

- `discrete_sac_update!` 使用固定温度 α，价值目标包含策略熵。actor 对全部动作求期望，在目标给定时策略概率正比于 `exp(Q/α)`。
- `awac_update!` 的自举值只包含策略期望 Q。actor 根据记录动作的优势做加权行为克隆，权重为 `min(exp((Q−V)/λ),max_weight)`。权重和其中的基线均不参与反向传播。若权重未触顶，状态内最优拟合概率正比于日志动作频数乘以 `exp(Q/λ)`。

日志共 8 条记录，两个状态下的动作 1 与 2 的频数均为 3 比 1。起点选动作 1 立即得 0.5，选动作 2 则进入第二状态，下一步选 1 或 2 分别得 0 或 1。取折扣 0.9、α = λ = 0.5。两种方法都使用 `Descent(1f0)` 进行 300 次全批更新，每步以 τ = 0.25 同步两个目标 critic。AWAC 的权重均未达到上限 100。

| 方法 | 起点选 2 的概率 | 第二状态选 2 的概率 | 策略概率最大绝对误差 |
| --- | ---: | ---: | ---: |
| 离散 SAC | 0.713866 | 0.880797 | 2.79 × 10⁻⁷ 以内 |
| 离散 AWAC | 0.306105 | 0.711234 | 2.36 × 10⁻⁷ 以内 |

第二状态的动作 2 奖励更高，两个方法都更偏向它。在起点，AWAC 对日志中常见动作的偏好足以改变首选动作。误差来自各自解析策略的对照，不能用这两个概率直接给算法排名。

## TD3+BC 的行为约束

[TD3+BC](../rl/td3.jl) 和 TD3 共用 `TD3Agent`、目标策略平滑、双 critic 与延迟更新。调用 `td3_bc_update!(agent, states, actions, rewards, next_states, terminated; alpha=2.5)` 前，需先将日志动作逐维缩放到 [−1,1]。训练与评估需使用一致的状态预处理。延迟策略步将最小化以下目标。

```math
L = \operatorname{mean}\big((\pi(s)-a)^2\big)
    - \frac{\alpha}{\max(\operatorname{mean}(|Q_1(s,\pi(s))|),\epsilon)}
      \operatorname{mean}\big(Q_1(s,\pi(s))\big)
```

分数整体在反向传播中保持常数。`td3_bc_loss` 返回克隆误差、Q 权重和总损失。设 α = 0 时，策略只做行为克隆，两个 critic 仍照常更新。

### 日志上零误差仍不足以保证控制效果

示例只有两个状态 s = ±1。真实奖励为 `1 − (u − s/2)²`，日志只包含最优动作 u = s/2。两个 critic 初始化为 `Q(s,u)=0.5+s·u`，完全拟合日志，因而每次更新的 critic 损失均为零。这个线性模型对未记录动作的外推仍有偏差。

| 训练方法 | s = 1 时的动作 | 真实平均奖励 |
| --- | ---: | ---: |
| TD3 | 0.980628 | 0.768997 |
| TD3+BC，α = 0.25 | 0.612356 | 0.987376 |
| 仅克隆策略，α = 0 | 0.500009 | 1.000000 |

每种配置做 400 次 critic 更新和 200 次策略更新。对 s = 1，令固定缩放系数下的策略梯度为零，得到 `2(u−0.5)(u+0.5) = α`。α = 0.25 时的正解约为 0.612372。这个对照特意使用了最优演示，纯克隆能从日志恢复最优动作。

## ICM 如何发现运动规律变化

[内在好奇心模块](../rl/icm.jl) 使用 `model=(encoder=..., inverse=..., forward=...)` 和绑定三者的优化器。逆模型根据当前和后继特征预测离散动作。前向模型接收当前特征和单热动作，预测后继特征。计算前向误差时，后继编码作为固定目标。逆模型仍可通过两端的特征学习。

`icm_update!(model, opt, states, actions, next_states; beta=0.2, eta=1)` 以 β 加权前向损失，以 1−β 加权逆向交叉熵。返回的 `bonus` 是更新前的半平方误差乘以 η。也可单独调用 `icm_bonus`。这里必须提供真实的下一帧，终止步也要保留重置前的观测。若数据没有下一帧，应先排除该样本。

在 −1、0、1 三个位置各试两个方向，共六种转移。正常运动每步左移或右移 1。实验使用 β = 0.5、η = 1 和 `Adam(0.03f0)`。训练 200 步后，逆模型能识别 6/6 个动作。正常运动的平均内在奖励从 0.833333 降至 0.000177。保持输入位置和动作不变、只把后继改成反方向，平均奖励变为 11.377146。这项检查衡量预测误差对动力学变化的响应，没有用它估计完整探索策略的外在回报。

## 双表更新与优先扫描

[网格示例](gridworld_sweeping.jl) 沿用 4 × 4 地图。目标在 (4,4)，陷阱在 (2,2)，共有 14 个非终止状态和 56 个状态动作对。独立的广度优先搜索给出最短路长度和最优 Q。折扣为 0.9，学习率为 1。

[表格 Double Q-Learning](../rl/double_q.jl) 的两张表独立存储。每次调用 `double_q_update!` 随机选一张表确定贪心动作，由另一张表估值，再更新第一张选中的表。实验按固定顺序遍历转移 40 轮。种子 1234 控制更新哪张表以及如何打破动作平局，两张表各更新 1,143 次和 1,097 次。评估时对 `double_q_values` 返回的双表均值取 `argmax`。

[优先扫描](../rl/sweeping.jl) 记录每个状态动作对的最新结果与前驱关系，适合小型确定性环境。重复观测会替换旧的前驱边。每次取出当前绝对 Bellman 残差最大的状态动作对，更新它，再重算自身和全部前驱的优先级。只有残差绝对值超过阈值（默认为 `1e-6`）且更新能改变 Float32 表值时，优先级才为正。相同优先级按首次观测顺序处理，选最大值需要线性扫描。为保持优先级有效，请仅通过该模型更新其 Q 表。

```julia
agent = TabularAgent(Int; n_actions=1, learning_rate=1, discount=0.5)
planner = SweepingModel(agent)
prioritized_sweeping_update!(planner, 1, 1, 0, 2, false; planning_steps=0)
prioritized_sweeping_update!(planner, 2, 1, 4, nothing, true; planning_steps=0)
@assert isempty(agent.q)
@assert sweep!(planner, 10) == 2
@assert agent.q[1][1] == 2 && agent.q[2][1] == 4
```

上面代码接续第一个 Julia 代码块。预算包含对刚观测到的转移所做的更新。设为 0 时只记录转移和优先级。没有正优先级的记录时提前停止。

| 方法 | 读取转移条数 | 直接更新 Q 次数 | 模型规划更新次数 | 最短路起点数 | 最大 Q 绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q-Learning 按记录顺序 | 56 | 56 | 0 | 5/14 | 0.900000 |
| 优先扫描 | 56 | 0 | 56 | 14/14 | 3.27 × 10⁻⁸ 以内 |
| Double Q-Learning | 2,240 | 2,240 | 0 | 14/14 | 3.27 × 10⁻⁸ 以内 |

前两行的 Q 更新次数相同，优先扫描还需要存储模型、查找最大优先级和重算前驱残差。最后一行用于核对双表收敛结果，训练预算更大。

## 相关论文

| 方向 | 资料 |
| --- | --- |
| 多智能体价值分解 | [VDN](https://arxiv.org/abs/1706.05296)、[QMIX](https://arxiv.org/abs/1803.11485) |
| 软价值与示范学习 | [Soft Q-Learning](https://arxiv.org/abs/1702.08165)、[SQIL](https://arxiv.org/abs/1905.11108)、[GAIL](https://arxiv.org/abs/1606.03476) |
| 离散策略和优势加权 | [Discrete SAC](https://arxiv.org/abs/1910.07207)、[AWAC](https://arxiv.org/abs/2006.09359) |
| 离线控制与内在奖励 | [TD3+BC](https://arxiv.org/abs/2106.06860)、[ICM](https://arxiv.org/abs/1705.05363) |
| 表格方法 | Sutton 和 Barto [《强化学习导论》](http://incompleteideas.net/book/the-book-2nd.html) 第二版第 6.7 和 8.4 节 |
