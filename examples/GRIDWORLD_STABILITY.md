# 学会最短路后，策略还会退步吗？

[上一轮 Double DQN](GRIDWORLD_REPLAY.md) 的种子 9602 在第 1,200 次更新时没有从所有起点走到目标。这次在相同的 4 × 4 网格、56 条固定转移和网络上观察五个检查点。**在这个例子里，增加更新次数不能保证策略更稳定。** 默认 DSW 环境中，第 900 次更新时优先回放从 14 个起点全部走出最短路，第 1,200 次降到 12 个，第 1,800 次恢复到 14 个。

## 复查两次撞墙

先用仓库里的原始记录生成交互页面。只需要 Python 3 标准库，输出路径需为新文件。

```sh
python3 examples/export_gridworld_stability.py evidence/gridworld-stability/native /tmp/gridworld.html
```

打开页面，保持种子 9602、优先回放和 1,200 次更新的默认选择。坐标以左上角为 (1,1)，行向下、列向右。点任意非终止格可同时查看两侧的路线，点训练次数可切换检查点。

- **优先回放**从 (1,2) 出发时，固定学习率策略对向上和向右的 Q 值分别为 0.55037 和 0.49578。向上越界后仍在原地，策略会重复同一步。从 (1,1) 出发也会进入这个循环。两项动作累计抽样 399 和 383 次。降学习率的策略改为向右，5 步到达目标。
- **均匀回放**在 (4,3) 把向下估为 1.05657，略高于直接向右进目标的 1.04428。向下越界导致 7 个起点超时。两种学习率下，向下和向右均分别抽样 341 和 350 次。分段方案的两个 Q 值为 0.88124 和 1.00072，选择向右。

两种失败都出现在已多次抽样的动作上。均匀回放的两种学习率在所有记录时刻都有相同的逐动作抽样计数。优先回放的 TD 误差会改变下一步抽样概率，不能假设改变学习率后两条采样序列仍相同。

## 配对实验

[训练脚本](gridworld_stability.jl)在每个种子内比较两种回放方式和两种学习率。Adam 初始学习率为 0.005，固定组全程不变，分段组从第 601 次更新开始改为 0.0005，保留优化器状态和回放池。其余设置沿用原实验，包括批量 16、beta 0.4 和每 20 次更新同步目标网络。每次运行都逐步核对分配与复用采样接口。训练到 2,400 次更新，保留 600、900、1,200、1,800、2,400 五个时点。没有根据评测结果选择检查点或提前终止。

两套计算配置都在同一台 DSW 的 AMD EPYC 上运行。默认配置使用原生 Julia 目标和 OpenBLAS 自动选择的 Cooperlake 内核。固定配置使用 Julia generic 目标和 Haswell 内核。每套配置有 15 个种子 × 2 种回放 × 2 种学习率，共 60 条训练记录和 300 个检查点。两套配置复用了种子，不能相加当作 30 个独立种子。历史种子 9601–9603 只用于复查上轮现象。下表只含新增的 9604–9615。

每个检查点对 14 个起点各走一次，最多 16 步。表中前三列成绩统计走出最短路的起点数，每列共 12 × 14 = 168 次。末列统计在这三个时点均达到 14/14 的种子数。检查点之间没有连续观测。

| DSW 默认配置 | 1,200 次 | 1,800 次 | 2,400 次 | 三次均为 14/14 |
| --- | ---: | ---: | ---: | ---: |
| 均匀回放，固定学习率 | 163 | 166 | 162 | 7/12 |
| 均匀回放，分段降学习率 | 168 | 168 | 168 | 12/12 |
| 优先回放，固定学习率 | 161 | 157 | 161 | 2/12 |
| 优先回放，分段降学习率 | 168 | 168 | 168 | 12/12 |

| DSW 固定计算配置 | 1,200 次 | 1,800 次 | 2,400 次 | 三次均为 14/14 |
| --- | ---: | ---: | ---: | ---: |
| 均匀回放，固定学习率 | 163 | 166 | 161 | 7/12 |
| 均匀回放，分段降学习率 | 168 | 168 | 168 | 12/12 |
| 优先回放，固定学习率 | 161 | 152 | 166 | 3/12 |
| 优先回放，分段降学习率 | 168 | 168 | 168 | 12/12 |

在默认配置下，分段组第 900 次更新的优先回放为 165/168，三个起点走了更长的路线。到第 1,200 次更新，两种分段策略都达到 168/168，但 Q 值仍有误差。均匀回放和优先回放的平均绝对误差分别为 0.00618 和 0.01744。仅凭本次数据，无法断定优先回放更好，也不能把这个学习率日程推广到其它任务。

## 离线复算和重跑

[独立校验器](check_gridworld_stability.py)从目标反向广度优先搜索，重新计算最短路和各动作的参考 Q 值。它从 CSV 的四个 Q 值恢复贪心动作，按上、下、左、右的顺序打破平局，逐格重放并核对回合结果、抽样总数、累计次数和每一对第 600 次更新的记录。每套配置还核对 [上一轮](../evidence/gridworld-replay/) 6 个固定学习率检查点的训练摘要和评测值。摘要由训练程序对初始参数、逐步槽位、权重、TD 误差和当前参数计算。策略表只含检查点数据，离线校验可核对已记录的摘要，重建摘要需要重新训练。

```sh
out=$(mktemp -d)
for mode in native controlled; do
  python3 examples/check_gridworld_stability.py "evidence/gridworld-stability/$mode" \\
    --reference "evidence/gridworld-replay/dsw-$mode.csv" --report "$out/$mode.csv"
done
python3 examples/test_gridworld_stability.py
```

仓库保留默认配置的[汇总](../evidence/gridworld-stability/native/summary.csv)和[策略](../evidence/gridworld-stability/native/policy.csv)，以及固定计算配置的[汇总](../evidence/gridworld-stability/controlled/summary.csv)和[策略](../evidence/gridworld-stability/controlled/policy.csv)。`n_*` 表示对应状态和动作被训练批次抽中的累计次数，包含重复抽样。CSV 的 Q 值按 Float64 文本导出以保留底层 Float32 数值。

重新训练需要 Julia 1.12.6 和 `rl` 项目锁定的 Flux 环境。第二条训练命令只适用于支持 Haswell 内核的 x86-64 主机。脚本用新目录保存结果。快速检查可在训练和校验命令中都加 `--smoke`，只运行种子 9601 的两个检查点。非 DSW 默认环境可省略 `--reference`，另行比较两端差异。

```sh
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_VERBOSE=2
julia --startup-file=no --compiled-modules=existing --project=rl \\
  examples/gridworld_stability.jl --out "$out/native"
OPENBLAS_CORETYPE=Haswell julia --cpu-target=generic --startup-file=no \\
  --compiled-modules=existing --project=rl examples/gridworld_stability.jl --out "$out/controlled"
python3 examples/check_gridworld_stability.py "$out/native"
python3 examples/check_gridworld_stability.py "$out/controlled"
```

[浏览器检查](check_stability_viewer.py)另需 Python Playwright 和 Chromium。用以下命令检查全部 150 种选择的两侧动作、路线、Q 值、抽样次数和种子分布。可用 `--chromium PATH` 指定浏览器。

```sh
python3 examples/check_stability_viewer.py evidence/gridworld-stability/native /tmp/gridworld.html
```
