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

## 起点可行性校验

`search_path` 在目标判定和格点哈希之前检查起点。非有限字段、负时间、超过
`t_max`、低于 `s_min`，以及速度、加速度或 jerk 越界，均返回空路径和
`found=false`，展开数和生成数为零。先前已到达终止条件的越界起点会直接报告
成功，例如 `t=t_max, v=v_max+1`。五个终止起点的十条断言在修复前全部失败。
合法上下边界仍可到达目标，`s_max` 保持距离终止条件，允许起点已超过该位置。
自定义 `feasible` 仅在内置起点检查通过后调用。

继而补充常加速度边内的最低位置检查。允许负速度时，起止位置均合法仍可能
在速度由负转正的内点越过 s_min，例如 s=0.1、v=-1、a'=2、dt=1，
中间最低位置为 -0.15。内点恰好触边则保留。速度在边内是线性的，无其它内点极值。

速度和 jerk 的浮点容差分别以当前运算尺度及所比较的边界计算，避免另一侧
大边界扩大本侧约束。原 v_max=1e8 会将下界容差放宽至约 1.49，错误放行
从 v=0.5 以 a'=-1 持续一秒的边，并把真实 -0.5 速度夹成零。
速度容差保留 128eps 的局部尺度余量以容纳累计舍入，仅参考当前速度及本步前后加速度，
不使用未选加速度或规划时长。路径审计同样检查位置内点最小值。新增连续极值及宽区间
回归，同时保留原停车触边测试。

## Batch K 的连续交通间距

新增 `edge_min_gap_to(start, stop, actor)`，计算目标车与自车在整条搜索边
上的最小有符号纵向间距。自车沿原有常加速度边运动，使用起点位置和速度、
终点加速度。目标车仍用其绝对时间的常加速度模型。相对位置是二次函数，
因此检查两端和区间内可能的最小值即可，计算量不随时间步长增加。
函数同时包含存储的两个端点及积分末端，以覆盖边界舍入。
外部构造的路径可用 `path_kinematics_consistent` 另行校验端点一致性。

新增 `edge_yield_gap_ok` 可同时用于搜索与事后检查。
`search_path` 的可选 `edge_feasible(current, successor)` 在原
`feasible(node)` 通过后、格点插入前运行。零边的已达目标起点不触发边回调，
起点安全条件继续由 `feasible` 负责。
原节点谓词和默认点采样行为保持兼容。路径 API 可显式选择连续检查。

```julia
include("astar/astar_final.jl")
using .JuliaFunAStar
start = Node(0.0, 0.0, 1.0, 0.0, 0.0)
goal = Node(1.0, 1.0, 1.0, 0.0, 0.0)
lim = SearchLimits(t_step=1.0, t_max=1.0, s_max=10.0,
    v_min=0.0, v_max=2.0, v_cruise=1.0,
    a_min=-1.0, a_max=1.0, a_num=3, j_min=-2.0, j_max=2.0)
lead = LonActor(0.2, 0.0, 2.0)
result = search_path(start, goal; lim,
    feasible = n -> yield_gap_ok(n, lead; gap=0.0),
    edge_feasible = (a,b) -> edge_yield_gap_ok(a,b,lead; gap=0.0))
path_yields_to(result.path, lead; gap=0.0, continuous=true)
path_min_gap_to(result.path, lead; continuous=true)
```

数值见证使用一秒时间步、自车初速度 1、目标初位置 0.2、初速度 0、
加速度 2。原节点搜索选择自车加速度 0，代价 3.0，两端间距均为 0.2，
但半秒处间距为 -0.05。启用边回调后选择自车加速度 -1，代价 4.1，
连续最小间距为 1/30，默认点采样仍得到原先结果。

新增测试覆盖该见证、时间平移、恰好触边、单点/空路径、输入校验、
回调顺序及未启用回调的兼容行为。另对 100 条不同曲线各独立采样 2001 点，
验证解析最小值不大于采样值，且误差满足二次函数采样间距的理论上界。
完整模块测试与既有 A* benchmark smoke 均通过，基准五个场景的路径、代价
及计数保持逐位一致。测试将 `JULIAFUN_PLOT_DIR` 指向临时目录。

该接口检查一维投影间距，不包含车长、横向占据或一般非恒加速度目标模型。
这些约束可由调用方在 `edge_feasible` 中提供。外部状态的非有限字段及
倒序时间会被拒绝。中间算术发生溢出或严重抵消时使用精确回退，最终间距
本身无法表示为有限数时会被拒绝。

连续间距的数值复核同时改进了原有离散判据的计算。节点、边和路径现在均先
计算目标相对于自车的位移，再与要求间距比较，避免将小 gap 加到大世界坐标。
例如两车初位置同为 1e16、目标速度 0.5、自车静止，一秒后的正确间距为 0.5，
直接先计算两个世界位置再相减会得到零。默认路径仍只检查存储节点。

严重抵消或中间溢出时，精确二进制有理数回退避免丢掉余项，也不修改全局
BigFloat 精度。测试包含反向运动、1e200 时刻的多项式抵消以及 2^1000
量级项消去后仅剩 0.25 的内部间距，并与 8192 位独立参考值比较。
连续路径直接取边最小值，单点路径使用相同相对位移。空路径保留 Inf 最小
间距和可行的约定，gap/atol 参数仍须合法；单点非有限状态会一致拒绝。
