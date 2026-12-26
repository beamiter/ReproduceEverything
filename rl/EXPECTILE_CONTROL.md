# 用 Expectile TD 学习风险敏感的决策

在相同的观测下，动作 1 稳定获得 1.5 分，动作 2 以相同概率获得 −2 分或 4 分。普通 Q 学习估计后者的均值 1。对正误差赋予更高权重时，学习到的偏好会改变。

[实现](expectile_control.jl)直接复用 `TabularAgent`，每个风险水平 τ 使用一张独立的表。以下接口都返回更新前的有符号 TD 误差。

| 入口 | 表格含义 | 自举项 |
| --- | --- | --- |
| `expectile_td_update!(v, s, r, y, done; expectile=τ)` | 固定策略下的状态价值，设置 `n_actions=1` | `V[y]` |
| `expectile_q_update!(q, s, a, r, y, done; expectile=τ)` | 异策略控制 | 下一状态的最大动作价值 |
| `expectile_sarsa_update!(q, s, a, r, y, b, done; expectile=τ)` | 同策略控制 | 实际选出的下一动作 `b` 对应的价值 |

## 从零开始

在仓库根目录使用 `julia --project=rl`。每轮把两个等概率结果各采一次并随机排列，以减少小样本频率波动。两套任务共用相同的回报序列。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL, Random

function lottery(τ, seed=2026)
    rng = MersenneTwister(seed)
    v = TabularAgent(Symbol; n_actions=1, discount=1)
    q = TabularAgent(Symbol; n_actions=2, discount=0.5, rng)
    for i in 1:4096
        v.learning_rate = q.learning_rate = 4f0 / (i + 4)
        for r in (rand(rng, Bool) ? (-2, 4) : (4, -2))
            expectile_td_update!(v, :lottery, r, nothing, true; expectile=τ)
            expectile_q_update!(q, :choice, 2, r, nothing, true; expectile=τ)
        end
        # 固定策略预测。第一次抛硬币决定直接拿 1.5 分，还是参加抽奖。
        for enter in (rand(rng, Bool) ? (false, true) : (true, false))
            expectile_td_update!(v, :first, enter ? 0 : 1.5, :lottery, !enter; expectile=τ)
        end
        # 最优控制。智能体自己决定是否参加。前一状态只需等待一步。
        expectile_q_update!(q, :choice, 1, 1.5, nothing, true; expectile=τ)
        expectile_q_update!(q, :root, 1, 0, :choice, false; expectile=τ)
    end
    return (draw=only(v.q[:lottery]), first=only(v.q[:first]),
            action=select_action(q, :choice; explore=false), root=q.q[:root][1])
end

for τ in (0.25, 0.5, 0.75)
    println(τ, " ", lottery(τ))
end
```

Julia 1.12.6，种子 2026，初始表为空。固定策略的折扣为 1，控制任务的折扣为 0.5。

| τ | 抽奖解析值 | 抽奖估计 | 固定策略的第一步 | 贪心动作 | 等待一步后的折扣价值 |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0.25 | −0.5 | −0.50044 | −0.00056 | 稳定奖励 | 0.74931 |
| 0.50 | 1 | 1.00001 | 1.25001 | 稳定奖励 | 0.75000 |
| 0.75 | 2.5 | 2.50046 | 2.25050 | 抽奖 | 1.25084 |

## 判据与边界

对于两点等概率结果 `l ≤ h`，非对称平方损失的最优预测为 `(1−τ)l + τh`。令 δ 为一步目标减当前预测。δ 非负时取权重 τ，负时取 1−τ。两侧步长都除以 `max(τ, 1−τ)`，使有效步长不超过给定学习率且保持同一不动点。τ 为 0.5 时恢复普通 TD、Q 学习和 SARSA。

多步价值递归使用**条件 expectile**。例如 τ 为 0.75 时，固定策略先把抽奖估为 2.5，再把 1.5 和 2.5 的等概率选择估为 2.25。直接对整条轨迹的四个等概率回报 −2、1.5、1.5、4 拟合则得到 13/6。单张表只能表示一个风险水平，无法恢复完整的回报分布。

终止或折扣为零时，可将下一状态和下一动作传为 `nothing`。若时间上限截断后仍需自举，保留最终观测并设置 `done=false`。τ 必须在开区间 (0, 1) 内。更新使用 Float64 计算，再验证结果可存入 Float32。

[专项测试](test_expectile_control.jl)核对两个种子下的解析值、80 条转移与现有中性算法的逐步等价性、终止语义、极端数值及失败时的表格和随机状态。

```sh
julia --startup-file=no -O1 --project=rl -e 'using Test, Random; include("rl/rl_final.jl"); using .JuliaFunRL; include("rl/test_expectile_control.jl")'
```
