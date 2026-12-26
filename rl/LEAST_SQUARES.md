# 用 LSTDQ 和 LSPI 从离线记录学习控制策略

[LSTDQ 与 LSPI 实现](least_squares.jl)复用 [TabularDataset](batch_control.jl)。
给每个状态动作对一个特征向量，各对可以共享参数。LSTDQ 评估指定策略，
LSPI 则反复评估和贪心改进策略，整个过程只读同一批历史转移。

## 从零学习三步决策

以下示例可从仓库根目录用 `julia --startup-file=no --project=rl` 运行。
三个状态都允许动作 1 立即拿到 0.25 并退出。动作 2 会前进一格，
到最后一格时拿到 2 并退出。动作 3 没有记录，始终不允许选择。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL

rows = [Transition(s, 1, 0.25, 0, true) for s in 1:3]
append!(rows, [Transition(1, 2, 0, 2, false),
               Transition(2, 2, 0, 3, false),
               Transition(3, 2, 2, 0, true)])
data = TabularDataset(3, 3, rows; discount=0.75)

# 三个立即退出的动作共享第一个权重，前进动作各有一个权重。
x = zeros(4, 3, 3)
x[1, 1, :] .= 1
for s in 1:3
    x[s+1, 2, s] = 1
end

start = ones(Int, 3)
baseline = lstdq(data, x, start)
fit = lspi(data, x; initial=start)
@assert baseline.values ≈ fill(0.25, 3)
@assert fit.converged && fit.policy == [2, 2, 2]
@assert fit.values ≈ [1.125, 1.5, 2.0]
@assert fit.values ≈ policy_iteration(data.model).values
```

第一轮只能看出最后一格应选动作 2。奖励随后逐轮向前传播，
第四轮策略不再改变。四个权重就能表示这六个有记录的状态动作对。
这里的对照值来自同一批记录对应的经验模型。

## 接口与求解

- `lstdq(data, x, policy; ridge=0.0)` 接受每个状态一个动作编号的向量，
  或每列和为 1 的动作 × 状态概率矩阵。返回的 `policy` 是归一化矩阵。
- `lspi(data, x; initial=nothing, ridge=0.0, max_iterations=100)` 接受确定性初始策略。
  默认从各状态有记录的最小动作编号开始，精确并列也取最小编号。
- `x` 是特征维度 × 动作数 × 状态数的有限实数数组。两者都返回
  `weights`、动作 × 状态的 `q`、每个状态的 `values` 和方程残差 `residual`。
  无记录的动作在 `q` 中为 `-Inf`，策略不能给它们分配正概率。
- LSPI 的 `policy` 是最后实际评估的动作向量，`greedy` 是下一候选向量。
  `iterations` 统计求解次数。只有 `:stable` 对应 `converged=true`。
  重访策略时返回 `:cycle`，耗尽预算时返回 `:limit`。

令 φ 是所记录状态动作对的特征，φ′ 是后继状态下按目标策略加权的平均特征。
终止样本的 φ′ 为零。样本数为 N，折扣为 γ。LSTDQ 解下列线性方程。

```text
A = (1/N) Σ φ (φ − γφ′)ᵀ + ridge · I
b = (1/N) Σ φ r
A w = b
```

每个状态动作对按出现次数加权，复制整批样本不改变正则强度。
LSPI 预先计算与策略无关的矩，复用经验模型中已按出现次数归一化的
继续转移概率。每轮重建策略相关项并用奇异值分解求解这个一般非对称的系统。
数值秩不足会抛出 `ArgumentError`，可调整特征或尝试正的 `ridge`。
`residual` 是 `A*w-b` 的无穷范数。即使残差很小，特征选择仍会影响策略质量。
该实现保留稠密经验模型，适于有限状态空间。

## 复核

```sh
OPENBLAS_NUM_THREADS=1 julia -O1 --startup-file=no --project=rl -e 'using Test, Random, LinearAlgebra; include("rl/rl_final.jl"); using .JuliaFunRL; include("rl/test_least_squares.jl")'
```

[测试](test_least_squares.jl)逐条重建八组固定种子的随机线性系统，
并覆盖终止、非均匀样本频率、随机目标策略、正则、秩亏、提前停止和策略循环。
算法参考 Lagoudakis 与 Parr 的 [Least-Squares Policy Iteration](https://www.jmlr.org/papers/v4/lagoudakis03a.html)。
