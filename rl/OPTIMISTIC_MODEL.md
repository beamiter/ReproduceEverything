# R-MAX 与 MBIE-EB 在线探索

[实现](optimistic_model.jl)适合状态数较少、转移概率未知的离散任务。两种算法都在与环境交互时更新经验模型，通过求解模型选择下一步动作。规划过程中不会调用环境或采样未来轨迹。

## 从零学习延迟奖励

在仓库根目录运行 `julia --startup-file=no --project=rl`，输入以下代码。三个状态各有两个动作。动作 1 立即领取 0.2 并结束，动作 2 向前移动一格，只有在第三格执行才获得 1。初始时两个动作都没有观测，平局优先动作 1。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL

function advance(s, a)
    a == 1 && return (nothing, 0.2, true)
    s == 3 ? (nothing, 1.0, true) : (s+1, 0.0, false)
end

for model in (OptimisticModel(3, 2; algorithm=:rmax, known_after=1, discount=0.8),
              OptimisticModel(3, 2; algorithm=:mbie_eb, beta=0.2, discount=0.8))
    trial = train_optimistic!(model, () -> 1, advance; episodes=8, max_steps=3)
    plan = optimistic_plan!(model)
    @assert trial.returns == [0.2, 0.2, 0.2, 1, 1, 1, 1, 1]
    @assert plan.policy == [2, 2, 2]
    @show model.algorithm trial.lengths plan.values
end
```

两种策略都在第 4 回合首次领取远端奖励。每种算法共调用 21 次环境步。回合记录使用未折扣总奖励。无探索奖励时，从起点连续前进的折扣回报为 `0.8^2 = 0.64`。MBIE-EB 的规划值包含探索奖励，评估实际收益时使用独立环境回合。

## 经验模型与缓存

模型严格检查奖励上界。`Transition` 将奖励保存为 Float32，例如 0.1 转换后略大于 Float64 的 0.1。使用这类记录时可以用相同精度指定上界，例如 `reward_bound=0.1f0`。

- 状态和动作 ID 从 1 开始。可传入布尔矩阵 `legal[action, state]` 限制动作。每个状态至少有一个可行动作。所有真实奖励的绝对值都要小于等于 `reward_bound`，折扣满足 `0 ≤ γ < 1`。
- `select_action(model, s)` 按乐观 Q 值贪心选动作，`optimistic_update!(model, s, a, r, next_s, terminated)` 记录真实一步，也可传入单步 `Transition`。终止时后继可填 `nothing`。训练回调 `step(s,a)` 按 `(next_s, reward, terminated)` 返回，达到 `max_steps` 只截断当前回合，经验模型仍记录最后一步的真实转移。
- 奖励均值和后继概率的分母都是总访问数 N。终止样本计入 N，但不增加后继计数。经验 Bellman 目标为 `T = mean_reward + γ Σ_y count(y, a, s) V(y) / N`。
- R-MAX 对访问次数不足 `known_after` 的动作使用乐观值 `U = reward_bound / (1-γ)`。达到阈值时采用经验目标 T 并冻结这对状态动作。达到阈值后再传入有效样本会返回 `false`。随机环境可提高阈值，避免用首次观测代表有噪声的奖励或转移。
- MBIE-EB 对未访问动作使用 U，对已访问动作使用带上界的 `min(U, T + beta / sqrt(N))`。新样本始终更新统计量。令 `beta=0` 可核对已访问动作的经验 MDP 解。
- `optimistic_plan!` 返回独立的 `values`、`q`、`policy` 快照、收敛残差 `residual`、该解的迭代次数 `iterations` 以及是否复用了上次求解的 `reused`。R-MAX 在一对状态动作跨过阈值时使计划失效，MBIE-EB 每次记录后使计划失效。下一次查询按需刷新所有状态。超过迭代预算会报错，未收敛结果不会进入缓存。不要直接修改模型内部数组。
- 模型空间和每轮 Bellman 扫描均为 O(A S²)。缓存命中时单状态选动作只需 O(1)。单个模型面向串行交互。

[测试](test_optimistic_model.jl)使用含终止概率的解析例子，并将八组随机任务的零奖励加成解与 `FiniteMDP` 的值迭代比较。在仓库根目录可单独运行以下命令。

```sh
julia -O1 --startup-file=no --project=rl -e 'using Test,Random; include("rl/rl_final.jl"); using .JuliaFunRL; include("rl/test_optimistic_model.jl")'
```

算法来源为 Brafman 与 Tennenholtz（2002）的 *R-MAX – A General Polynomial Time Algorithm for Near-Optimal Reinforcement Learning* 和 Strehl 与 Littman（2008）的 *An Analysis of Model-Based Interval Estimation for Markov Decision Processes*。本例展示有界折扣任务上的算法行为，未复现实验论文的样本复杂度界。
