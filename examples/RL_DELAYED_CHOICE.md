# 立即拿分，还是继续等待

[同一批交互记录](rl_delayed_choice.jl)可以用于比较乐观探索、离线策略迭代和风险敏感控制。
实验从空模型开始，使用 Julia 1.12.6 和 CPU，首次运行前安装 `rl` 的依赖。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/rl_delayed_choice.jl
```

## 决策和数据来源

在第 1 格选择动作 1，可以立即领取 0.225 并结束。动作 2 向前一格。
从第 2 格起选择动作 1 只能得到零分。连续 5 次选择动作 2 可以在最后一格抽奖，
以相等概率获得 0 或 1。每一步的折扣为 0.9。

- [R-MAX](../rl/OPTIMISTIC_MODEL.md) 从零探索 1,200 个回合，每对状态动作收到 128 个样本后冻结估计。
  种子 42 共执行 4,720 次真实交互，记录含冻结之后的所有样本。
- [LSPI](../rl/LEAST_SQUARES.md) 读取全部记录，以每个状态动作对的独热向量作为特征。
  此处选择完整基底，便于用解析解核对结果。该模块的另一个示例用四维特征表示六个状态动作对。
- [Expectile Q-learning](../rl/EXPECTILE_CONTROL.md) 在同一批样本上打乱一次顺序，
  为每个风险水平分别训练 100 轮，逐轮衰减学习率。两个离线步骤都不再调用环境。

## 结果

在这批数据中，末端中奖比例 p 为 0.5。末端奖励之外的转移都是确定性的，
所以起点继续前进的解析估值为 `0.9^4 × τp / (τp + (1−τ)(1−p))`。
指数 4 对应第一次动作与第五次动作之间的四次折扣。

| 估计方法 | 继续前进的估值 | 解析值 | 起点动作 |
| --- | ---: | ---: | --- |
| LSPI | 0.32805 | 0.32805 | 继续 |
| Expectile Q，τ = 0.2 | 0.12906 | 0.13122 | 立即领取 |
| Expectile Q，τ = 0.5 | 0.32924 | 0.32805 | 继续 |
| Expectile Q，τ = 0.8 | 0.52768 | 0.52488 | 继续 |

R-MAX 最终也选择继续。只有 τ = 0.5 时，Expectile Q 的目标等于均值。
调高 τ 会增加正预测误差的权重，表中的高估值不能解读为更高的平均收益。
若环境包含多段随机转移，需要逐步计算条件 expectile。

[集成测试](../rl/test_delayed_choice.jl)检查固定种子重跑、真实步数与记录数、
LSPI 收敛和三个风险水平的解析值。相关算法都已纳入 `rl/rl_final_test.jl`，
也可只运行新增测试。

```sh
julia -O0 --startup-file=no --project=rl -e '
    using Test, Random, LinearAlgebra
    include("rl/rl_final.jl")
    using .JuliaFunRL
    for topic in ("true_online", "expectile_control", "optimistic_model", "least_squares", "delayed_choice")
        include("rl/test_" * topic * ".jl")
    end'
```
