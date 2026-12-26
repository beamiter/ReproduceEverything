# 用 True Online TD(λ) 和 SARSA(λ) 学习延迟奖励

[实现](true_online.jl)用特征向量预测状态价值或动作价值，适合逐步接收观测的线性模型。
TD(λ) 评估固定策略。SARSA(λ) 还要从行为策略中选出下一动作，并在更新后执行这个动作。

## 两次观测如何分配奖励

在仓库根目录启动 `julia --project=rl`，执行以下代码。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL

c = TrueOnlineTrace(2; learning_rate=0.5, discount=0.8, lambda=0.75)
a, b = [1., 0.], [0., 1.]
true_online_td!(c, a, 0, b, false)
true_online_td!(c, b, 1, nothing, true)
@assert trace_values(c,a)[1] ≈ 0.3
@assert trace_values(c,b)[1] ≈ 0.5
@assert iszero(c.eligibility)
```

奖励只在第二步出现。第二个特征直接获得 0.5 的更新，第一个特征仍留有
0.8 × 0.75 的资格迹，所以获得 0.3。若 λ 为零，第一个特征在本回合中不会变化。

## 从零训练动作策略

第一步选择动作 1 可以立即获得 0.3。选择动作 2 后，下一步需要选中动作 1 才能获得 1。

```julia
using Random
rng = Xoshiro(711)
agent = TrueOnlineTrace(2, 2; learning_rate=0.15, discount=0.9, lambda=0.75)
for _ in 1:400
    first_action = select_action(agent, a; epsilon=0.25, rng)
    if first_action == 1
        true_online_sarsa!(agent, a, 1, 0.3, nothing, nothing, true)
    else
        next_action = select_action(agent, b; epsilon=0.25, rng)
        true_online_sarsa!(agent, a, 2, 0, b, next_action, false)
        reward = next_action == 1 ? 1 : -1
        true_online_sarsa!(agent, b, next_action, reward, nothing, nothing, true)
    end
end
@assert (select_action(agent,a), select_action(agent,b)) == (2,1)
```

`trace_values` 返回所有动作的估计值。`select_action` 默认取最小编号的最大值动作。
时间上限打断回合时，传入最后的真实观测和相应动作，用 `terminated=false` 和
`truncated=true` 保留自举值并清空资格迹。真正终止时可用 `nothing` 省略后继。
手动调用 `reset!` 也只清空回合记忆。各并行轨迹需要独立的学习器。

## 前向视图对照

每个动作占用独立的权重列。用 x 表示只在当前动作列上非零的特征，
q 和 q′ 表示本次更新前的两个预测，q_old 为上一步保存的后继预测。
实现直接对各列运算，避免构造包含大量零值的动作特征。

```text
δ = r + γ q′ − q
e = γ λ e + (1 − α γ λ eᵀx) x
w = w + α δ e + α (q − q_old) (e − x)
q_old = q′
```

[测试](test_true_online.jl)独立重建每个轨迹前缀的在线 λ 回报，
从初始权重逐项重放该前缀，核对每一步的误差、权重和预测值。
覆盖一列和三列权重、λ 取 0、0.65 和 1、非零初始化、终止和时间截断。
异常输入和数值溢出会在写入权重前被拒绝。

算法参考 van Seijen 与 Sutton（2014）的 [True Online TD(λ)](https://proceedings.mlr.press/v32/seijen14.html)。
