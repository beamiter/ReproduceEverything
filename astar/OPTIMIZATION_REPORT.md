# A* 纵向搜索：从 Pluto notebook 抽出可测模块

## 结论

根目录 `a_star_search.jl` 是 Pluto notebook：算法 cell、交互 `@bind`、
`@show`/`@time`、以及约 1000 行内嵌 Manifest 缠在一起；`include` 即跑搜索并
绘图。`Node` 的 `==` 用 `hash(a) == hash(b)` 定义，哈希碰撞会把不同状态判成
相等，且哈希**不含加速度**，开闭集会错误合并。

现结构：

```
astar/
  astar_final.jl       # module JuliaFunAStar（无 Plots / 无副作用）
  astar_final_test.jl  # 契约测试 + fancy 场景 + 绘图 gallery
  Project.toml         # DataStructures + Plots + Test
  plots/               # 测试写出的 PNG gallery
  OPTIMIZATION_REPORT.md
```

根目录曾经的 `a_star_search.jl` shim 已删除。

## 问题与处理

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **依赖边界** | Pluto + Plots + PlutoUI + 内嵌 Manifest | 核心仅 `DataStructures`；测试侧加 `Plots` |
| **副作用** | include 即 `@show` / `@time` / 画图 / `@bind` | `include` 无副作用；显式 `search_path`；图只在测试写出 |
| **`Node` 相等** | `==(a,b) = hash(a)==hash(b)` | 连续场相等；开闭集用 `SearchKey` 按 `(t,s,v,a)` 格子 |
| **哈希缺 `a`** | 同 `(t,s,v)` 不同加速度合并 | 格子键含加速度 bin |
| **邻居类型** | `neighbors = []` → `Any[]` | `Vector{Node{T}}` |
| **输入契约** | 常量硬编码、几乎不检查 | `SearchLimits` 校验步长、箱体、`a_num`、`v_cruise` |
| **扩展预算** | 无上限，坏极限下可能跑飞 | `max_expansions` 默认 200_000 |

## 使用

```bash
cd astar
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. astar_final_test.jl
```

```julia
include("astar/astar_final.jl")
using .JuliaFunAStar

lim = SearchLimits()
start = Node(0, 0, 12.2148, 0, 0)
goal = Node(5, 17.6424, 0, 0, 0)
result = search_path(start, goal; lim=lim)
```

## Fancy 场景与 plots/

测试套件在契约回归之外追加一组运动场景，并把图写到 `astar/plots/`
（工业风暗色主题，对齐 `traj/plots`）：

| 文件 | 场景 |
| --- | --- |
| `cruise_hold_svaj.png` | 笔记本同款巡航 → `GoalHorizon` 的 SVAJ 四联图 |
| `cruise_phase.png` / `brake_phase.png` | `s–v` / `v–a` 相图（时间着色） |
| `soft_launch_svaj.png` | 静止起步 `GoalDistance`（Horizon  alone 会偏好原地不动） |
| `hard_brake_svaj.png` | 高速切入距离目标并减速 |
| `jerk_envelope_compare.png` | 同 BVP、软/硬 `|j|_max` 叠图 |
| `goal_distance_svaj.png` | `GoalDistance s≥35` |
| `yield_lead_svaj.png` / `yield_lead_st.png` | 跟驰让行：慢车前车 + bumper gap 约束 |
| `overtake_other_svaj.png` / `overtake_other_st.png` | 超车：邻道 1D 投影，`s–t` 交叉点标注 |
| `overtake_blocked_st.png` | 同目标但锁 yield 墙 → 被迫让行、无法超越 |
| `neighbor_fan_*.png` | 加速度格子邻居扇（`a₀=0` vs `a₀=a_max` jerk 裁剪） |
| `search_budget.png` / `comfort_proxies.png` | 扩展预算与 jerk/accel 舒适度代理 |
| `gallery_dashboard.png` | 四联总览 |

## 验证

`astar_final_test.jl` 覆盖：极限契约、格子相等性回归、邻居 jerk/速度箱、
笔记本同款巡航起点搜索、扩展预算终止、`path_timeseries` / `path_metrics`
（含 Round 86 `mean_abs_j`、Round 100 `mean_abs_v` / `mean_abs_a`）、
`path_within_limits` / `path_time_consistent` / `path_kinematics_consistent`
（Round 61：恒加速度邻居公式审计）/ `path_edge_cost_sum`（Round 71：与
`g_cost` 对齐）/ `path_jerk_sign_changes`（Round 77：jerk 符号翻转舒适度）/
`path_accel_sign_changes`（Round 91：加速度符号翻转）、以及 fancy 场景的
可行性 / `GoalDistance` 到达 / soft-jerk 包络 / 邻居扇裁剪 / PNG 产出。

交通相关：`LonActor` + `search_path(...; feasible=)` 支持 yield bumper gap；
`path_yields_to` / `path_overtakes` / `path_min_gap_to` 审计跟驰与超车。

## Batch H

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **边界后继的舍入** | `neighbor_nodes` 用绝对 `eps(T)` 判 `t_max`，`v`/`j` 精确比较：`t_step=0.2,t_max=3` 时第 15 层 `t=3.0000000000000004` 被剪掉，`GoalHorizon` 永远到不了（7614 次扩展后 `found=false`）；刹停到 `v_min=0` 常算出 `-3e-15` 被剪，车只能以 ≈0.2 m/s 蠕行；`j_max` 恰为整数格步（如 2.2）时 20 个单步跃迁丢 4 个 | 容差 `sqrt(eps)`×尺度（`t` 按 `t_step`，`v`/`j` 按边界量级），通过后 `v`/`j` 夹回箱内 |
| **非有限目标坐标** | `GoalDistance` 文档说 `goal.s` 非有限回退 `s_max`，但启发式仍用 `Inf/NaN`，所有优先级相同，展开顺序随堆偶然 | 启发式目标与目标判定同回退（`s→s_max`，`t→t_max`）；与有限目标结果逐位一致 |
| **非格点起始时间** | 搜索键用绝对 `round(t/t_step)`，偶数舍入把相邻两层并入同一格（`t_step=0.25`：0.375、0.625 都是 2），子节点撞上已关闭的父格 | 搜索键的时间分量按距起点的步数计；时间平移不变（静止等待 g 从 7.435 回到 4.0） |
| **搜索簿记** | `PriorityQueue{SearchKey}` + 3 个 `Dict`/`Set`，每次堆交换都写 `Dict` 索引；每次扩展新分配邻居数组 | 格子首次出现分配稠密 id（每个邻居一次哈希探测），g/父/关闭/堆位置用数组；堆按原 `PriorityQueue` 的上浮/下沉/删除顺序重放，等优先级出队顺序不变；邻居缓冲复用 |

基准 `benchmarks/astar_search.jl`（单线程，3 次预热，15 次取中位数；参考实现为
95b6c9a 原样代码，5 个测试场景结果逐位一致）：cruise 4663 次扩展 19.7→7.3 ms，
预算耗尽场景 80000 次扩展 681→181 ms，各场景 2.7–5.6×，分配字节少 4.2–5.2×
（机器 4 核同时被其他任务占用，计时有噪声）。`--smoke` 做快速一致性检查。
核心模块不再 `using DataStructures`；该依赖仍留在 `Project.toml`，供基准中的参考实现使用。
