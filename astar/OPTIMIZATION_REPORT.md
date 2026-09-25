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
  astar_final_test.jl
  Project.toml
  OPTIMIZATION_REPORT.md
```

根目录曾经的 `a_star_search.jl` shim 已删除。

## 问题与处理

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **依赖边界** | Pluto + Plots + PlutoUI + 内嵌 Manifest | 仅 `DataStructures` + `Test` |
| **副作用** | include 即 `@show` / `@time` / 画图 / `@bind` | `include` 无副作用；显式 `search_path` |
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

## 验证

`astar_final_test.jl` 覆盖：极限契约、格子相等性回归、邻居 jerk/速度箱、
笔记本同款巡航起点搜索、扩展预算终止、`path_timeseries` / `path_metrics`
（含 Round 86 `mean_abs_j`、Round 100 `mean_abs_v` / `mean_abs_a`）、
`path_within_limits` / `path_time_consistent` / `path_kinematics_consistent`
（Round 61：恒加速度邻居公式审计）/ `path_edge_cost_sum`（Round 71：与
`g_cost` 对齐）/ `path_jerk_sign_changes`（Round 77：jerk 符号翻转舒适度）/
`path_accel_sign_changes`（Round 91：加速度符号翻转）。
