# 检查点选择能否跨地图复现？

**固定学习率时，筛掉会循环或落入陷阱的策略，再按残差保留历史模型，改善最明显。** 在 1,872 个评测时点中，最新策略有 1,295 次从所有起点都走最短路，图筛选后为 1,835 次。分段降低学习率后，最新策略本来就有 1,849 次全通过，图筛选和严格价值上升都为 1,856 次。

本轮把[上一轮的选点规则](GRIDWORLD_REFRESH.md)用于[六张网格地图](GRIDWORLD_SCALE.md)。每张地图分别从头训练，同一次训练的五个选点规则共用相同的候选模型。结论适用于这些离散、确定、全部转移已知的环境。

![五种检查点选择规则按学习率分组](../evidence/gridworld-transfer/transfer.png)

[下一轮的绕路预算实验](GRIDWORLD_BUDGET.md)逐一复查了图筛选下到达但绕路的 25 个评测时点，并为 Julia 选点器增加了可选的每起点步数上限和路径回放。

## 复查三个成功与失败案例

在仓库根目录执行以下命令即可生成离线页面，只需 Python 标准库。输出文件须为新路径。

```sh
python3 examples/export_gridworld_transfer.py evidence/gridworld-transfer /tmp/gridworld-transfer.html
```

页面上半部按选定的学习率和回放配置统计整个评测区间。下半部可选任意两个方法、检查点和起点，蓝色格子代表能到达目标但会绕路。三个案例按钮使用固定学习率和优先回放，均在完成全组比较后选取，用于解释差异。

| 案例 | 地图与种子 | 当前更新 | 图筛选选中的更新 | 最新模型最短路 | 恢复后最短路 |
| --- | --- | ---: | ---: | ---: | ---: |
| 避开循环 | 8 × 9 中部，9701 | 7,500 | 3,000 | 0/70 | 70/70 |
| 到达但绕路 | 8 × 9 中部，9708 | 6,000 | 4,500 | 70/70 | 61/70 |
| 没有合格候选 | 8 × 9 目标旁，9706 | 7,500 | 7,500，回退 | 0/70 | 0/70 |

- 种子 9701 的第 3,000 次策略违反了四个严格上升条件，但从每个起点出发都能走出最短路。严格筛选当时没有合格候选，图筛选保留了这份策略。
- 种子 9708 中，较早策略的最大残差为 0.11229，低于当前的 0.22862。尽管所有起点都能到达，仍有 9 个起点绕远。从 (2,1) 出发用 16 步，最短为 14 步。
- 种子 9706 在这个检查点之前和当时都没有通过图筛选的模型。回退结果包含在总成绩中。实际使用时可以读取 `fallback` 决定是否拒绝使用这一候选。

[Julia 演示](gridworld_pick_demo.jl)为三个案例重新训练模型，把选中候选的 Flux 参数写入文件，加载到单独构造的网络，再逐格核对 Q 矩阵、动作和实际回放结果。[重跑结果](../evidence/gridworld-transfer/restored.csv)中的训练摘要和动作均与主实验一致。三个案例单独复跑，不重复计入主实验。

## 五种选择规则

令 V(s) 为格子 s 的四个动作中最大的 Q 值。取使 Q 最大的动作，平局按上、下、左、右的顺序选第一个。最大绝对 Bellman 残差沿用上轮定义，对完整转移表计算 `max |r + γ V(s′) − Q(s,a)|`，终止转移只用奖励作为目标。所有筛选都只使用当前及以前的检查点。最大残差相同时保留较早模型。

| 方法 | 候选与排序 | 全起点最短路 | 全起点到达 | 回退次数 |
| --- | --- | ---: | ---: | ---: |
| 最新 | 当前模型 | 3,144 | 3,212 | — |
| 固定首个模型 | 首次保存的模型 | 2,938 | 3,029 | — |
| 最小残差 | 已保存模型中残差最小 | 3,586 | 3,610 | — |
| 严格上升 | 排除陷阱动作及非终止转移中 V 不严格上升的策略，再选最小残差 | 3,655 | 3,667 | 111 |
| 图筛选 | 排除循环和陷阱路径，再选最小残差 | **3,691** | **3,716** | 28 |

分母均为 3,744。严格上升和图筛选在没有合格候选时都回退到最新模型。图筛选的 28 次回退中有 1 次所有起点都失败。无回退的 3,716 次全部能到达，仍有 25 次未能从全部起点走出最短路。

图筛选把每个非终止格连到其贪心动作的唯一后继。从任意未判定格出发，若走回当前路径或进入陷阱则拒绝，若走到目标或已验证路径则标记整段可到达。每个格子最多加入路径一次，时间和额外空间均与格子数成正比。严格价值上升一定排除循环，但学习出的价值函数可能沿一条正确路线下降。图筛选直接检查后继关系，因此能保留这些候选。它只判定能否到达，不读取最短路距离。

这一差别在全部 5,472 个新种子候选中出现了 702 次，即策略从各起点均可到达，但未通过严格上升。按单个评测时点比较，图筛选比严格上升多 45 次全通过、少 9 次，净增 36 次。与最新模型相比，图筛选有 550 次把未全通过改成全通过，也有 3 次让全通过变成未全通过。按 12 个种子分别合计所有配置，图筛选相对最新模型的净增量为每个种子 36–52 次。

### 训练和统计口径

使用 Julia 1.12.6、Flux 0.16.10，DSW 上的 AMD EPYC 与单线程 OpenBLAS Cooperlake 内核。新种子为 9700–9711。在 4 × 4、5 × 6、8 × 9 地图上分别把陷阱放在中部或目标正上方。两种回放方式为均匀和优先回放，α 为 0 或 0.6。Adam 固定学习率为 0.005，分段方案从第 601 次实际更新起降到 0.0005。网络、批量 16 与每 20 次同步目标网络的设置与此前相同。

按地图大小分别将基础更新次数乘以 1、2、5，使每条转移的平均抽样预算一致。基础时刻 600–2,400 每隔 100 次保存一次，首次模型分别在实际更新 600、1,200、3,000 次。主指标只统计基础时刻 1,200–2,400 的 13 个检查点，早期记录可以被选中。每种方法有 6 张地图 × 2 个回放配置 × 2 个学习率配置 × 12 个种子 × 13 个时点。同一种子的多次测量相互关联，不能当作数千次独立训练。

除 288 条训练记录外，另复跑历史种子 9679 和 9692 在 8 × 9 目标旁陷阱、优先回放、分段学习率下的训练。两条记录中与上一轮重合的 20 个检查点核对动作和摘要，不计入本轮对照。共 5,510 份 Q 表、206,948 个逐格记录。各地图和配置的详细结果见[汇总 CSV](../evidence/gridworld-transfer/cohorts.csv)。`improved`、`tied`、`worse` 是每个种子在 13 个时点的全通过次数与最新模型比较的结果。

## 在训练中使用 Julia 选点器

[GridWorldPicker](gridworld_picker.jl) 只用 Julia Base。每次保存时输入一份 4 行的 Q 矩阵，列对应 `picker.cells` 中的非终止格，按列遍历且行号变化最快。示例中的 `model`、`feature`、`updates` 分别是训练网络、与模型一致的状态编码和当前训练更新数。

```julia
include("examples/gridworld_picker.jl")
using .GridWorldPicker
picker = Picker((8,9), (7,9), (8,9); rule=:graph)
# 每次保存时调用下列两行，同一条训练轨迹复用同一个 picker
Q = hcat([model(feature(s)) for s in picker.cells]...)
result = update!(picker, updates, Q; payload=Flux.state(model))
```

`result.residual`、`eligible` 和 `violations` 描述当前候选，`result.picked` 返回选中的更新数、动作、Q 表和传入的载荷。载荷会被深拷贝。可以只传模型文件名以节省内存，文件必须各自独立且保持不变。选点器保留最新和最佳合格候选，不依赖全部历史。另支持 `rule=:ascent` 或 `:residual`。此实现使用本实验的固定奖励、折扣和墙壁规则。改变环境后需相应修改转移和残差计算。

## 从归档重新核验

在仓库根目录执行。Python 标准库可独立重放所有策略，重新计算选点规则和汇总。运行 Julia 的归档检查还需要系统提供 `gzip`。二进制文件按地图分别存放小端 Float32 值，顺序遵循 `records.csv.gz` 的记录顺序。每份表按格子逐列保存四个动作。

```sh
e=evidence/gridworld-transfer
python3 examples/gridworld_transfer.py --verify "$e" --reference evidence/gridworld-refresh/guard.csv.gz
python3 examples/test_gridworld_transfer.py
julia --startup-file=no examples/test_gridworld_picker.jl --archive "$e"
```

[浏览器复核](check_transfer_viewer.py)需要 Playwright 和 Chromium。按上面的命令生成 HTML 后，执行 `python3 examples/check_transfer_viewer.py "$e" /tmp/gridworld-transfer.html`，可追加 `--chromium PATH`。复核包括所有地图的汇总与 360 对策略比较。

## 重新训练或使用分片

先安装 `rl` 项目锁定的依赖。以下命令运行全组实验和三次额外恢复演示。输出目录必须为新路径。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_VERBOSE=2
out=$(mktemp -d)
julia --startup-file=no --project=rl examples/gridworld_transfer.jl --out "$out/raw"
python3 examples/gridworld_transfer.py --build "$out/raw" --out "$out/archive"
julia --startup-file=no --project=rl examples/gridworld_pick_demo.jl "$out/restore"
```

DSW 实测使用 `--compiled-modules=existing`，每张地图单独运行。两张 8 × 9 地图各按 `--seeds 9700:9703`、`--seeds 9704:9707`、`--seeds 9708:9711` 拆分。其它地图各使用完整种子区间。分片时为训练命令追加 `--layout 8x9-gate --seeds 9700:9703` 等参数，并为每份提供独立新目录。只有包含 9700 的 8 × 9 目标旁陷阱分片额外运行历史对照。

```sh
python3 examples/check_gridworld_transfer.py "$out/merged" --merge "$out"/parts/* \\
  --reference evidence/gridworld-refresh/guard.csv.gz
python3 examples/gridworld_transfer.py --build "$out/merged" --out "$out/verified" \\
  --reference evidence/gridworld-refresh/guard.csv.gz
```

原始训练摘要与 CPU、BLAS 配置有关，在不同平台上可省略 `--reference` 单独验证新结果。本仓库的 Q 表足以重算选点和策略表现。检查逐动作抽样次数和误差需要完整的 `policy.csv`。从头复现所有训练摘要需要重新训练。
