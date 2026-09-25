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
