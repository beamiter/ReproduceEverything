# 网格世界的优先回放 Double DQN

[后续稳定性实验](GRIDWORLD_STABILITY.md)复核了本次第 1,200 次更新的结果，追踪了种子 9602 的循环路线，并在另外 12 个种子上比较两种学习率。

[实验入口](gridworld_replay.jl) 复用 [完整批量示例](gridworld_dqn.jl) 的
4×4 网格、56 条固定转移、最短路参考值和评测函数。在相同的数据及更新
预算下比较均匀回放（alpha=0）与优先回放（alpha=0.6）。每个设置同时
训练两个相同初始化的模型，分别调用 `sample_batch!` 和 `sample_batch`。

```sh
julia --startup-file=no --project=rl examples/gridworld_replay.jl --out results/replay.csv
julia --startup-file=no --project=rl examples/gridworld_replay.jl --smoke --out results/replay-smoke.csv
```

完整组使用种子 9601、9602、9603，每次训练 1,200 次更新。模型为隐藏维度
32 的 DuelingNetwork，Adam 学习率 0.005，批量 16，折扣 0.9，固定 beta
0.4，Huber delta 10，每 20 次更新同步目标模型。所有 56 条转移在开始时
以相同优先级写入池，训练中使用更新函数返回的原始 TD 误差回写优先级。
抽样有放回，重复槽位沿用最后一次回写。池内数据在训练中不覆盖。

每次更新逐项检查槽位与数据集内容、重要性权重、损失和 TD 误差相等。
训练后核对所有模型参数、所有非终止状态 Q 值及随机流。CSV 中的
`equivalent_updates` 给出通过这些检查的更新次数。快速检查仅用种子
9601，每个 alpha 训练 40 次，验证接口和训练链路，不要求学会最短路径。

CSV 逐行保存种子、alpha、更新预算、Q 平均和最大绝对误差、成功到达数、
最短路径数、陷阱数、截断数和末次批量损失。评测从所有 14 个非终止状态
出发，使用确定性贪心动作，最多执行 16 步。Q 误差对照图遍历得到的最短
路径参考值。程序先验证精确表格策略达到 14/14 最短路径。

两个 alpha 使用相同模型初始化与随机种子，但优先级改变后，抽样槽位及
后续优化轨迹会自然不同。CSV 保存全部结果，未按评测结果选种子或调参。
这是一项完整枚举的小型离线控制实验，不能推断复杂环境的样本效率。

## 两台机器的复现结果

DSW 使用 AMD EPYC，本地对照使用 Intel Core i9-14900K。两台机器均用
Julia 1.12.6、Flux 0.16.10 和单线程 OpenBLAS。每份完整报告有六组实验，
每组逐步核对 1,200 次更新。36 组实验内的两种采样接口都通过了核验。
初始参数、每次更新的采样槽位、重要性权重、更新后的 TD 误差以及末次参数
依次按内存字节写入 `trace_sha256`，用于比较这两台 x86-64 机器的训练记录。
该摘要不含末次损失或贪心评测的统计值，完整 CSV 另行比较。

下表给出两端固定为 `--cpu-target=generic` 和
`OPENBLAS_CORETYPE=Haswell` 的结果。两份 CSV 逐字节一致。

| 种子 | 均匀回放最短路径 / 14 | 优先回放最短路径 / 14 | 均匀 Q MAE | 优先 Q MAE |
| ---: | ---: | ---: | ---: | ---: |
| 9601 | 14 | 14 | 0.060208 | 0.038893 |
| 9602 | 8 | 14 | 0.093836 | 0.048095 |
| 9603 | 14 | 14 | 0.082861 | 0.078187 |

这组对照中，均匀回放有 6 个起点超时，优先回放全部到达。下表每行合计
三个种子的 42 个起点。所有配置均未进入陷阱。右列将每组训练摘要和
本地固定配置的同种子、同 alpha 摘要比较。

| 主机与原始 CSV | Julia 目标 | OpenBLAS 内核 | 均匀最短路 | 优先最短路 | 摘要相同 |
| --- | --- | --- | ---: | ---: | ---: |
| [本地默认](../evidence/gridworld-replay/local-native.csv) | native | Haswell | 36/42 | 42/42 | 6/6 |
| [DSW 默认](../evidence/gridworld-replay/dsw-native.csv) | native | Cooperlake | 35/42 | 40/42 | 0/6 |
| [DSW 只改 Julia](../evidence/gridworld-replay/dsw-generic.csv) | generic | Cooperlake | 35/42 | 40/42 | 0/6 |
| [DSW 只改 BLAS](../evidence/gridworld-replay/dsw-blas.csv) | native | Haswell | 36/42 | 42/42 | 6/6 |
| [本地固定配置](../evidence/gridworld-replay/local-controlled.csv) | generic | Haswell | 36/42 | 42/42 | 6/6 |
| [DSW 固定配置](../evidence/gridworld-replay/dsw-controlled.csv) | generic | Haswell | 36/42 | 42/42 | 6/6 |

在两次使用原生 Julia 目标的运行中，让 DSW 与本地都使用 Haswell 内核后，
训练摘要和最短路计数已经一致，Q 平均绝对误差仍有至多 4.17e-17 的差异。
两端再统一 Julia 目标后，完整 CSV 也一致。单独改变 Julia 目标没有
消除默认 BLAS 内核之间的差异。不能由此推断其它模型和设备均可逐位复现。

## 复跑固定配置

以下命令适用于支持 Haswell 指令集的 x86-64 主机。先按仓库说明安装
`rl` 项目锁定的依赖。`OPENBLAS_VERBOSE=2` 可查看实际载入的内核。
输出路径需为新文件。最后一条命令比较完整记录。

```sh
out=$(mktemp -d)
OPENBLAS_CORETYPE=Haswell OPENBLAS_VERBOSE=2 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  julia --cpu-target=generic --compiled-modules=existing --startup-file=no --project=rl \
  examples/gridworld_replay.jl --out "$out/replay.csv"
cmp "$out/replay.csv" evidence/gridworld-replay/dsw-controlled.csv
```

保持其余参数不变，分别移除 `--cpu-target=generic`、
`OPENBLAS_CORETYPE=Haswell` 或两者，可复跑 DSW 另外三组对照。
