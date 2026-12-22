# 优先回放的失效与恢复

[跨地图复测](GRIDWORLD_TRANSFER.md)在不同尺寸和陷阱位置上复查严格上升条件，并增加直接检测循环和陷阱的 Julia 选点器。

[上轮实验](GRIDWORLD_SCALE.md)中，8 × 9 目标旁陷阱地图的种子 9622 出现了 51 个连续评测时点无人到达目标。入口转移一度连续 900 次更新没被抽到。本轮把训练采样与检查点选择分开检验。

**定期补抽能缩短等待时间，没有提高新种子的全通过率。** 在另一批种子上，给检查点增加严格上升条件后，4,536 个评测时点里有 4,320 次从所有起点走出最短路。与单用最小残差相比只增加 10 次，全部来自同一个种子。保留原有优先回放默认行为。

![三组独立种子的配对结果](../evidence/gridworld-refresh/study.png)

## 怎样计分

每个种子都从头训练到第 9,000 次更新。在第 4,500 至 9,000 次之间每 20 次保存一个检查点，共 226 个。主指标使用第 5,240 至 9,000 次的 189 个时点。每个时点从地图的 70 个非终止格分别出发，按贪心策略走最多 72 步。**全通过**要求所有起点都按最短路径到达目标。**零到达**表示全部 70 个起点都失败。

三组各用 24 个不同的新种子。每组每种方案的分母是 24 × 189 = 4,536 个时点，按种子等权。相邻检查点相关，不应当作数千次独立训练。第二组与第三组沿用原始优先回放，只改变评测时选哪个检查点。它们是分别设计、先后运行的实验，不跨组直接比较。

## 1. 每十批替换一批

训练使用完整的 280 条离线转移、Dueling Double DQN、α = 0.6、β = 0.4、批量 16。Adam 学习率从第 601 次更新起由 0.005 降至 0.0005，每 20 次同步目标网络。在同一台 DSW 上使用 Julia 1.12.6、Flux 0.16.10 和单线程 OpenBLAS Cooperlake 内核。

同一种子的实验在第 5,220 次更新之前完全配对，包括第 5,220 次。第 5,221 次起，干预组在每十次更新中的第一次替换整批样本，共替换 378 批。各组仍按原算法抽取优先回放候选，替换批次用独立随机源生成，训练步数和实际批量保持相同。替换批次的样本权重为 1，计算出的 TD 误差写回真正参与更新的槽位。其余批次正常使用优先回放。干预也改变了损失权重和后续的优先级，无法单独识别样本等待时间的因果效应。

| 训练方案 | 生成替换批次的方法 | 全通过时点 | 零到达时点 | 入口转移平均等待 |
| --- | --- | ---: | ---: | ---: |
| 原优先回放 `per` | 不替换 | 3,896 / 4,536 | 2 | 52.5 次更新 |
| 随机补抽 `random` | 从 280 条转移均匀有放回抽取 16 条 | 3,806 / 4,536 | 15 | 29.2 次更新 |
| 轮转补抽 `cycle` | 固定一次乱序排列，每批连续取 16 条，到末尾绕回 | 3,891 / 4,536 | 10 | 20.9 次更新 |

[种子 9628–9651 的逐项结果](../evidence/gridworld-refresh/paired.csv)显示，轮转相对原方案有 9 个种子改善、9 个不变、6 个变差。按所有起点累计，轮转的最短路比例从 98.10% 增至 98.51%，但净增的 1,306 条中，单个种子 9641 就贡献了 1,552 条，其余种子合计减少 246 条。

轮转的任意 18 个连续替换批次含 288 个位置，覆盖全部 280 条转移。第 5,400 次更新起，逐更新实测所有槽位距上次抽样的最大间隔为 179 次。这个保证针对固定的离线池。CSV 的 `max_age` 在轮转刚开始时仍会包含干预前的等待时间。

### 历史案例单列

目标在 (8,9)，(7,9) 是陷阱。入口转移特指从 (8,8) 向右一步到达目标。历史种子 9622 已经在第 5,120 次更新时失效，本轮在第 5,220 次之后干预，只能检验失效后的恢复。原组的 226 个摘要和动作记录与上轮逐一吻合。

| 方案 | 干预后首次抽到入口的更新 | 首个有起点到达的评测 | 干预后零到达时点 / 189 |
| --- | ---: | ---: | ---: |
| 原优先回放 | 6,132 | 6,140 | 45 |
| 随机补抽 | 5,231 | 5,560 | 16 |
| 轮转补抽 | 5,381 | 5,520 | 14 |
| 轮转跳过入口 `omit` | 6,030 | 6,040 | 40 |

最后一行只改变轮转批次，将其中的入口向右动作换成同格向左。普通优先回放仍可抽到入口。这项替换同时增加了向左动作的抽样，不能将两组差值完全归因于入口。历史案例不进入新种子汇总。

## 2. 用已有转移挑选检查点

在新种子 9652–9675 上不改变训练。每个时刻只考虑第 4,500 次起至该时刻已经保存的模型。在 280 条已知转移上计算最大绝对 Bellman 最优性残差，选择残差最小者，并列时取最早的模型。

```text
非终止转移的目标 = reward + γ × max Q(next_state, ·)
终止转移的目标   = reward
最大残差         = max |目标 − Q(state, action)|
```

选择时不使用最短路参考答案或策略回放分数。[逐种子结果](../evidence/gridworld-refresh/selection-counts.csv)中，最新模型、固定第 4,500 次模型、最小残差选点分别全通过 4,007、3,591、3,853 次。相对使用最新模型，最小残差有 15 个种子改善，6 个不变，3 个变差。种子 9665 单独减少了 158 次，足以抵消多项小幅收益。最大残差在本组中不能稳定代理路径质量。

## 3. 增加严格上升条件

用另一批未参与前两组分析的种子 9676–9699，按相同日程训练。令 V(s) 为该模型在格子 s 的最大动作价值。逐一检查所有格子的贪心动作，落入陷阱直接拒绝，进入目标则通过，其余转移要求 V(next) 严格大于 V(s)。对合格的历史模型仍按最小残差选择，尚无合格模型时使用当前最新模型。

在这张有限、确定且所有转移已知的地图上，严格上升排除了自环和多步循环。通过筛选的策略至多经过 70 个非终止格就必须到达目标。这项保证不包括最短路径和回退时点，也不能直接应用于转移未知或随机的环境。

| 方案 | 全通过时点 / 4,536 | 零到达时点 | 最后一次全通过的种子 / 24 |
| --- | ---: | ---: | ---: |
| 最新模型 | 4,046 | 50 | 22 |
| 固定第 4,500 次模型 | 3,591 | 0 | 19 |
| 最小残差 | 4,310 | 0 | 23 |
| 严格上升后选最小残差 | 4,320 | 0 | 23 |

[第三组逐种子报告](../evidence/gridworld-refresh/guard-counts.csv)中，严格上升加残差相对最新模型有 14 个种子改善、9 个持平、1 个变差。相对单用残差，23 个种子持平，仅种子 9681 增加 10 次。不能将相对最新模型的全部收益归给筛选条件。4,509 个有合格模型可选的时点中，所有起点均到达。种子 9679 贡献了全部 27 个回退时点，累计有 29 条路线超时。种子 9692 最终选取第 5,120 次更新的策略，70 个起点都可到达，只有 69 个走最短路。

## 复核与重跑

在仓库根目录执行。以下操作使用 Python 标准库，打印的汇总表可与归档的 CSV 对比。交互页面默认显示历史案例，切换种子可查看另外三条训练曲线和对应策略。后两组选点实验见上面的表格与逐种子 CSV。

```sh
e=evidence/gridworld-refresh
out=$(mktemp -d)
python3 examples/check_gridworld_refresh.py "$e" --reference evidence/gridworld-scale/focus-9622.csv --report "$out/paired.csv"
cmp "$out/paired.csv" "$e/paired.csv"
python3 examples/checkpoint_selection.py --verify "$e/selection.csv.gz" --report "$e/selection-counts.csv"
python3 examples/checkpoint_selection.py --guard --verify "$e/guard.csv.gz" --report "$e/guard-counts.csv"
python3 examples/export_gridworld_refresh.py "$e" "$out/view.html"
python3 examples/test_gridworld_refresh.py
python3 examples/test_checkpoint_selection.py
```

[浏览器测试](check_refresh_viewer.py)可选，需要 Playwright 和 Chromium。运行 `python3 examples/check_refresh_viewer.py "$e" "$out/view.html"`，也可追加 `--chromium PATH` 指定可执行文件。

在装好 rl 项目依赖后，以下命令重新训练。每组需使用新目录。可用 `--diagnostic` 单独运行 9622，或用 `--seeds 9628:9651` 的子区间运行其余种子。每个训练配置保留两个同步训练的模型，分别使用分配及复用输出的采样接口，只有一份配对结果进入统计。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for mode in refresh selection guard; do
  case "$mode" in
    refresh) set -- ;;
    selection) set -- --selection 9652:9675 ;;
    guard) set -- --guard 9676:9699 ;;
  esac
  julia --startup-file=no --compiled-modules=existing --project=rl examples/gridworld_refresh.jl --out "$out/$mode" "$@"
done
python3 examples/check_gridworld_refresh.py "$out/refresh" --details
python3 examples/checkpoint_selection.py --build "$out/selection" --out "$out/selection.csv.gz" --report "$out/selection-counts.csv"
python3 examples/checkpoint_selection.py --guard --build "$out/guard" --out "$out/guard.csv.gz" --report "$out/guard-counts.csv"
```

DSW 上分片运行后，使用 `python3 examples/check_gridworld_refresh.py DIR --merge PART1 PART2 ...` 在新目录合并同一组的全部分片。后两组须分别加 `--selection` 或 `--guard`。压缩归档能检查配置覆盖、动作回放、配对摘要或已存残差的前缀选择。独立重算抽样间隔、Q 误差、残差和严格上升条件需要下载包中的原始二进制记录。`draws.u16` 保存每次更新实际使用的 16 个一基槽位，`q.f32` 按检查点、列优先格子、四个动作的顺序存储 Q 值。两者均为小端，训练顺序与 CSV 一致。动作次序为上、下、左、右。
