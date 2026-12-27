# R2D2 能记住第一步的线索吗

在[五步回忆任务](r2d2.jl)里，第一步等概率显示左或右，第二步留空，第三步才要求报告方向。两种情况下，第三步的输入完全一样。答对得 1 分，答错得 −1 分。第四步等待，第五步固定得 0.5 分并结束。只有第三步的动作影响回报。

[原来的单进程实验](RL_ADAPTATION.md#循环-double-dqn-怎样记住已经消失的线索)枚举了 16 条序列。这里由两个进程用主进程发来的策略与环境交互。训练后，先按原样评估左右两种线索，再将第一步输入置零，保留相同的网络、步数和时钟信号。遮挡后两种历史完全相同，确定性策略只能答对一种。

若想让每个进程独立交回数据，可试[独立采集与顺序重放](RL_R2D2_STREAM.md)。这个版本记录每一批的交付顺序，并支持跳过策略滞后超过指定次数的批次。

## 复现

在仓库根目录使用 Julia 1.12.6。首次安装依赖后可离线运行。脚本通过 Julia 标准库 Distributed 启动两个本地工作进程，需要允许本机回环通信。脚本退出时会清理这两个进程。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/r2d2.jl
```

## 同步训练的动作价值

默认的网络和回放种子分别为 933、934。两个采集进程的随机流由轮号和进程在列表中的位置决定。表中是第三步两个动作的价值，已还原到原始分数尺度。

| 首步线索 | 报左 | 报右 | 贪心选择 |
| --- | ---: | ---: | --- |
| 左 | 1.405811 | −0.596658 | 左 |
| 右 | −0.593963 | 1.407244 | 右 |

最大绝对误差为 0.002244。遮住首步线索后，模型对两种情况输出完全相同的价值，答对次数从 2/2 降到 1/2。

[五次训练的完整记录](../evidence/rl-r2d2/results.txt)覆盖网络种子 933 至 937，回放种子为网络种子加一。采集种子每次都用轮号 1 至 10。五次训练的可见和遮挡结果一致，四项价值的最大绝对误差在 0.002208 至 0.006189 之间。这组对照只改变网络初始化和回放抽样，未测试新的任务分布。

```sh
julia -O0 --startup-file=no --project=rl -e 'include("examples/r2d2.jl"); run_r2d2(933:937)'
```

## 同步训练每轮做什么

1. 主进程把当前的 12 维 GRU 和读出层发给两个工作进程。每个进程按 ε 贪心策略采集 16 个回合，探索率分别是 0.2 和 0.8。即使随机选动作，网络也读取这一步的观测。
2. 收齐后按进程列表顺序写入主进程的 `IndexedReplayBuffer`。一条序列含整个五步回合。新序列采用当前最高优先级，空缓冲区从 1 开始。进程完成的先后顺序不影响写入顺序。
3. 每轮更新 20 次，每次有放回抽 16 段。前两步只预热隐藏状态，后三步计算损失，采用两步 Double DQN 目标，折扣为 0.9。Adam 学习率为 0.02，每 10 次更新复制一次目标网络。
4. 重复 10 轮，共 320 个回合、1,600 次环境交互和 200 次更新。每轮打印的平均回报包含探索动作，按未折扣的总分计算，取值范围为 −0.5 到 1.5。

这里复现 [Kapturowski 等人的 R2D2](https://openreview.net/forum?id=r1lyTjAqYX) 的循环状态、序列优先回放和变换后的多步目标。这个 CPU 实验只衡量左右两种线索的回忆能力。

## 采集下一轮时训练当前批次

默认模式收齐数据、完成 20 次更新后，再发出下一轮采集请求。加上 `--pipeline`，主进程在这 20 次更新之前就发出请求。两个进程可以在主进程训练时采集，但新序列要等本轮优先级写回完成才入库。这样不会在训练中途覆盖正在更新的回放槽位。

```sh
julia -O0 --startup-file=no --project=rl examples/r2d2.jl --pipeline
```

`policy_version` 是采集时网络已经完成的更新次数。`lag_updates` 是入库时主进程的更新次数减去这个版本号。第一轮必须先采集才能训练，之后每轮最多提前发出一批。

| 采集轮次 | 同步模式的策略版本 | 提前采集的策略版本 | 入库时已完成更新 | 提前采集落后的更新次数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 |
| 2 | 20 | 0 | 20 | 20 |
| 3 | 40 | 20 | 40 | 20 |
| 10 | 180 | 160 | 180 | 20 |

表中只计算新序列入库时的策略差距。旧序列仍留在回放里，抽到时可能来自更早的版本。两种模式都有 320 个回合、1,600 步和 200 次更新。提前采集会改变策略看到的数据，不能从训练分数推断运行速度。

### 两种调度的五次对照

以下两列是每次训练结束时四个动作价值的最大绝对误差。每一行共用相同的网络初值、回放种子和采集种子。十次训练在保留线索时均答对 2/2，遮挡时均答对 1/2。

| 网络种子 | [同步训练](../evidence/rl-r2d2/results.txt) | [提前采集](../evidence/rl-r2d2/pipeline.txt) |
| ---: | ---: | ---: |
| 933 | 0.002244 | 0.001403 |
| 934 | 0.002208 | 0.003825 |
| 935 | 0.005094 | 0.002486 |
| 936 | 0.006189 | 0.002643 |
| 937 | 0.002615 | 0.004067 |

这五组数据中，提前采集的误差有三组较小、两组较大。单看默认种子会漏掉这种差异。可用同一对进程依次复跑五次。

```sh
julia -O0 --startup-file=no --project=rl -e 'include("examples/r2d2.jl"); run_r2d2(933:937; pipeline=true)'
```

### 在其他任务中使用

将以下代码放在训练函数内部。假定已按脚本创建两个进程、加载环境函数，并且缓冲区中已有一批可供抽样的序列。

```julia
pending = start_recurrent_round(model, cue_environment, pids;
    epsilons=[0.2, 0.8], episodes_per_actor=16, sequence_length=5,
    seed=round_id, policy_version=updates)
try
    for _ in 1:20
        recurrent_dqn_replay_update!(model, target, opt, buffer, 16;
            burn_in=2, n_steps=2, config, rescale_epsilon=0.001)
        updates += 1
        updates % 10 == 0 && hard_update!(target, model)
    end
    report = finish_recurrent_round!(buffer, pending)
    @show updates - report.policy_version
finally
    close(pending)
end
```

`start_recurrent_round` 返回后即可更新普通 CPU 数组中的网络参数。不要把可变权重放在进程共享的存储里。`finish_recurrent_round!` 等待所有进程并按给定顺序入库。每个请求只能提交一次，失败后也要重新发起。若放弃这一批，`close` 会等待采集完成并丢弃结果，重复调用没有副作用。采集失败不会撤销主进程已经做过的学习更新。

## 从网络输出还原分数

[学习端](../rl/recurrent_dqn.jl)的 `rescale_epsilon` 默认为 `nothing`，保留原有的普通回报。设为 0.001 后，两个网络都预测变换后的价值。变换单调递增，可以直接用在线网络输出选择动作。

```math
h(x) = \operatorname{sign}(x)(\sqrt{1+|x|}-1)+\epsilon x
```

计算目标时，由在线网络选后继动作，对目标网络给该动作的估值做逆变换，再按折扣累加原始奖励，最后变换整段回报。以两步目标为例，

```math
y_t=h\!\left(r_t+\gamma r_{t+1}+\gamma^2 h^{-1}\!\left(Q_{\rm target}(s_{t+2},\arg\max_a Q_{\rm online}(s_{t+2},a))\right)\right).
```

真终止去掉后继项。若片段提前结束，按实际剩余步数折扣并从末列观测自举。Huber 损失与序列优先级都使用变换后的误差。评估时用 `r2d2_unscale.(q)` 恢复分数。报告正确的解析价值为 `1 + 0.5 × 0.9² = 1.405`，错误为 `−1 + 0.5 × 0.9² = −0.595`。

## 换用自己的环境

- [采集器](../rl/recurrent_actor.jl)调用 `reset(rng)` 获取首个观测向量，再调用 `step(action, rng)` 获取 `(下一观测, 奖励, 是否终止)`。只有真终止可以省略下一观测，传入 `nothing`。若仅达到 `max_steps`，应保留有效的下一观测。
- 设 `sequence_length=4, stride=3, max_steps=9`，走满九步时得到第 1–4、4–7、6–9 步三个片段。最后一个片段对齐末尾，每段保存处理首个观测之前的隐藏向量。短于四步的回合计入统计，产生零个片段。训练前检查回放数量是否足够。若要让首段预热之后的每一步都参与损失，需满足 `stride ≤ sequence_length − burn_in`。
- [多进程入口](../rl/recurrent_workers.jl)要求每个进程预先加载同名的 `JuliaFunRL` 和环境函数。`make_env(i)` 按进程在列表中的位置返回上述两个回调。使用传入的随机数发生器，轮次间更换 `seed`。同一缓冲区须保持观测宽度、片段长度、动作定义和隐藏状态维度一致。
- 主进程负责创建和关闭工作进程。使用同步接口 `collect_recurrent_round!` 时，在调用返回前保持模型和缓冲区不变。如果某个进程报错，本轮所有片段均不写入回放。

## 测试

[片段边界](../rl/test_recurrent_actor.jl)、[双进程通信](../rl/test_recurrent_workers.jl)、[采集超时](../rl/test_recurrent_timeout.jl)、[断点恢复](../rl/test_recurrent_resume.jl)和[价值变换](../rl/test_recurrent_rescaling.jl)已接入 RL 测试入口。可单独运行循环网络的测试。

```sh
julia -O0 --startup-file=no --project=rl -e '
    using Test, Flux, Random
    include("rl/rl_final.jl")
    using .JuliaFunRL
    for topic in ("dqn", "rescaling", "actor", "workers")
        include("rl/test_recurrent_" * topic * ".jl")
    end'
```
