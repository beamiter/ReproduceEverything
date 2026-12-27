# GridWorld 每个起点最多能多走几步？

在 8 × 9 的中部陷阱地图上，种子 9708 训练到第 6,000 次更新时，图筛选选中了第 4,500 次的模型。这份模型的最大绝对 Bellman 残差更小（0.11229 对 0.22862），从 70 个起点都能到达目标，但其中 9 个会绕路。把允许多走的步数设为 0，选点器就会保留第 6,000 次的模型。从 (2,1) 出发，路程从 16 步缩短到 14 步。

![同一起点、同一训练前缀下的两条路线](../evidence/gridworld-budget/budget.png)

## 在离线页面复查

在仓库根目录运行下面两行，只需 Python 标准库。用浏览器打开输出文件，文件路径需事先不存在。

```sh
e=evidence/gridworld-transfer
python3 examples/export_gridworld_budget.py "$e" gridworld-budget.html
```

点击任一地图的非终止格，两侧都会从该格出发。实线表示所选策略，虚线表示一条避开陷阱的最短路。图中数字表示从该格出发多走的步数。切换时间轴可查看当时选中的模型，顶部三个按钮可循环查看图筛选和零步预算出现差异或共同回退的时点。底部汇总随地图、学习率和回放配置变化。

点击「导出两条路线 CSV」保存当前对比。每侧从第 0 步的起点写到目标、陷阱或首次重复格。列 `updates` 是当前训练进度，`picked` 是选中的检查点，`fallback` 表示该方法是否回退。列 `action` 表示离开该格的动作（1 上、2 下、3 左、4 右），末行留空。列 `distance` 表示该格距目标的最短步数，陷阱留空。

## 六张地图同时达标要训练多久

点页面顶部「六图达标分析」。保留分段学习率、优先回放、最新模型，要求 12 个种子在每张图的全部起点都走最短路。基础更新 **1,100** 次时第一次达到 12/12，但下一档就降至 11/12。按以下步骤定位退步。

1. 选第 1,200 行、种子 9702 的格子，数字 5 表示有 5 张图通过。可用方向键逐格查看。
2. 点橙色的「8x9 目标旁」卡片。上方两条路线都会跳到实际更新 6,000 次、起点 (6,9)。左侧最新模型从 69/70 个起点走最短路，这个起点多走 2 步。右侧图筛选保留第 4,000 次的模型，全部 70 个起点都走最短路。
3. 回到六图分析，把「每个起点」改为「到达目标」。同一格变为 6，因为绕路仍能到达。切回「走最短路」，把选点规则改为「图筛选」，观察首次通过和保持到末次的差别。

| 分段学习率、优先回放、全部走最短路 | 首次 12/12 | 至末次每档均为 12/12 的最早预算 |
| --- | ---: | ---: |
| 最新模型 | 1,100 | 2,400 |
| 图筛选 | 900 | 900 |
| 预算 0 步 | 900 | 900 |

表中为基础更新数。4 × 4、5 × 6、8 × 9 各乘 1、2、5 得到实际更新数，使每条转移平均分到的抽样预算一致。六图各自从头训练，同一编号配对，不在地图间复用模型。这里检查 600 到 2,400 的全部 19 档，每档间隔 100，包含下节主评测前的 6 档。只计种子 9700–9711，回退按实际路线评分。

「通过」先对六张图的合格种子取交集，再数种子。「保持」还要把当前和以后每个时点的交集再相交，要求**同一批种子**始终通过。例如首次达到 12/12 的第 1,100 次，只有 8 个种子在此后各档保持通过。末次 2,400 只需通过当次。保持数用未来记录做事后复查，不能作为在线停训条件。相邻记录之间、训练结束以后和新地图上的结果均未知。

切换「至少通过」可按 1 至 12 个种子查找首次和保持达标的基础更新数。选「导出当前 19 档 CSV」保存当前学习率、回放、规则及目标的完整序列。种子数门槛只影响页面标记，不删减导出行。六图分析的筛选独立于上方路线，点击地图卡片时才将对应配置传给路线区。

## 六张地图上的结果

本轮复用[跨地图实验](GRIDWORLD_TRANSFER.md)的 Q 表和评测窗口。每次只在当前及更早的候选中选择。图筛选要求所有起点都到达，预算筛选另外要求每个起点的步数减去该点的最短距离不超过预算。两者都选最大绝对 Bellman 残差最小的合格模型，平局取较早者。无合格候选时回退到最新模型，**回退结果可能违反上限**，仍计入下表。

| 规则 | 全起点最短路 | 全起点到达 | 无合格候选而回退 | 走最短路的起点累计次数 |
| --- | ---: | ---: | ---: | ---: |
| 最新模型 | 3,144 | 3,212 | — | 129,995 |
| 图筛选 | 3,691 | 3,716 | 28 | 139,110 |
| 预算 0 步 | **3,710** | 3,716 | 34 | **139,209** |
| 预算 2 步 | 3,691 | 3,716 | 28 | 139,110 |
| 预算 4 步 | 3,691 | 3,716 | 28 | 139,110 |

每种规则有 3,744 个评测时点，合计 139,776 次起点测试。前一轮图筛选通过但有绕路的 25 个时点可分成两组。

- **19 次能选到更好的路线。** 零步预算要求接受更大的残差，换来全部起点都走最短路，合计多 99 次最短路。19 次全部来自固定学习率、优先回放的三条训练记录。8 × 9 目标旁陷阱的种子 9700 和 9707 各占 9 次，中部陷阱的种子 9708 占 1 次。
- **6 次没有合格候选。** 全部来自 8 × 9 目标旁陷阱、分段学习率、均匀回放的种子 9700，在 9,500 至 12,000 次更新期间。零步预算回退到最新模型，每次仍有 5 个起点多走 2 步。这 6 次中，有 3 次的回退模型与图筛选选中的更新不同。另有 28 次两种规则都回退。

2 步和 4 步预算在全部 5,510 个检查点的选点和回退均与图筛选一致。预算越小，合格候选越少。零步预算需要已知地图的最短路作为选择依据，因此结果反映的是加入这一信息后能筛出哪些已有模型。训练算法、Q 值和贪心动作均未改变，不能据此推断训练质量提高或未知地图也有同样效果。

[分组 CSV](../evidence/gridworld-budget/cohorts.csv)按地图、回放、学习率和规则分成 120 行。`fallback_reached` 统计回退时仍全到达的次数，`residual_cost` 统计两者都有合格模型时预算筛选选中更大残差的次数。六张地图各有两种学习率、两种回放和 12 个种子（9700–9711），共 288 条训练记录。每条覆盖 19 个检查点，后 13 个计入主评测。同一训练中的多次测量相互关联。另两条历史对照仅参与归档验证。

## Julia 在线选点和单条路线回放

[选点器](gridworld_picker.jl)只依赖 Julia Base。下面的例子可直接从仓库根目录运行。第一次策略从 (2,1) 向上绕路，第二次改为向下。

```julia
include("examples/gridworld_picker.jl")
using .GridWorldPicker
p = Picker((3,3), (2,2), (3,3); rule=:bounded, max_extra_steps=0)
actions = [4,1,4,4,4,2,2]  # 与 p.cells 一一对应
q = [Float32(a == actions[i]) for a in 1:4, i in eachindex(actions)]
first_result = update!(p, 100, q)
path = trace_route(p, first_result.picked)  # 默认选最差起点
@assert first_result.fallback && first(path.cells) == (2,1)
@assert (path.steps, path.shortest_steps, path.extra_steps) == (5,3,2)

q[:,2] .= (0,1,0,0)
result = update!(p, 200, q)
@assert !result.fallback && result.picked.routes.shortest == 7
@assert trace_route(p, result.picked, (2,1)).steps == 3
```

- 每条训练轨迹使用一个选点器。Q 表的行表示四个动作，列按 `p.cells` 的列优先顺序排列。更新数必须严格递增。保留旧默认值 `rule=:graph`，使用非零预算时需显式指定 `:bounded`。
- `result.eligible` 和 `result.routes` 描述当前候选。`result.picked` 是选中快照，包含 `update`、`q`、`actions`、`payload`、`residual` 和 `routes`。需要严格执行上限时，先检查 `!result.fallback` 再使用快照。
- `routes` 提供到达数、最短路数、最大额外步数和第一个最差起点。若有失败，最大额外步数为 `nothing`，优先报告首个失败起点。`trace_route` 返回沿途格子、动作、步数、最短步数、额外步数和结局（`:goal`、`:trap` 或 `:cycle`）。无路可达时最短步数为 `nothing`。
- 构造时从目标反向广度优先搜索，排除陷阱。每份策略沿贪心后继遍历，复用已知路径长度，遇到环或陷阱则标记整段失败。地图预处理和单次策略诊断的时间、额外空间均与格子数成正比。选点器只保留最新和最佳合格快照。

## 复核与重训

[Python 报告](gridworld_budget.py)先由原归档核验器解压并核对 Q 值、动作、选点与汇总，再逐起点独立回放并遍历每段历史。下面命令中的输出目录须为新路径。第一条命令还可追加 `--budgets 0 1 3` 等互不重复的非负整数。定制预算的报告可交给同一 Julia 脚本核对。

```sh
e=evidence/gridworld-transfer
python3 examples/gridworld_budget.py "$e" --out /tmp/budget-results
python3 examples/gridworld_budget.py "$e" --verify evidence/gridworld-budget/cohorts.csv
python3 examples/gridworld_budget.py "$e" --verify-paired /tmp/budget-results/paired.csv
julia --startup-file=no examples/check_gridworld_budget.jl "$e" /tmp/budget-results/checkpoints.csv
python3 examples/test_gridworld_budget.py --julia julia
julia --startup-file=no examples/test_gridworld_picker.jl --archive "$e"
```

输出包含逐时点的 `checkpoints.csv`、分组的 `cohorts.csv` 和六图配对的 `paired.csv`。默认配对报告有 760 行，来自 2 种学习率、2 种回放、5 条规则、2 种目标和 19 档基础更新数。列 `criterion` 中 `shortest` 要求全部走最短路，`successes` 要求全部到达。六个地图列各自统计通过的种子数。`joint` 和 `retained` 是六图通过数与保持数，对应的 `joint_seeds` 和 `retained_seeds` 用空格分隔种子编号，空集留空。自定预算时，复核命令应使用相同的 `--budgets` 和参数顺序。

Julia 归档检查需要系统 gzip。合成测试还穷举 3 × 3 地图上 16,384 种贪心策略。只运行 Python 测试可去掉 `--julia julia`。已安装 Playwright 和 Chromium 时，可执行 `python3 examples/check_budget_viewer.py "$e" gridworld-budget.html`，也可追加 `--chromium PATH`。

[Flux 演示](gridworld_pick_demo.jl)重新训练三个案例，把合格快照写入独立的模型文件，再载入新网络，对照逐格 Q 值、贪心动作和实际路径。指定预算时，无合格模型的案例只写回退记录，`model_file` 留空。省略预算可复现上一轮图筛选演示，包括回退模型的恢复。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=rl examples/gridworld_pick_demo.jl /tmp/budget-models --max-extra-steps 0
```

[本轮重训记录](../evidence/gridworld-budget/decisions.csv)使用 Julia 1.12.6、Flux 0.16.10、AMD EPYC 和 OpenBLAS Cooperlake。三个训练摘要与原归档一致。种子 9701 选中第 3,000 次更新，9708 选中第 6,000 次，两份模型恢复后均有 70/70 个起点走最短路。9706 到第 7,500 次仍未合格，没有导出权重。这些重跑只用于核对恢复流程，未重复计入统计。不同 CPU 或 BLAS 配置可能改变训练轨迹。
