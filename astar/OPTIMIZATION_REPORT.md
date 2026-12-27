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
  clearance.jl         # 连续车距约束
  lookahead.jl         # 最优搜索的可达范围估计
  workspace.jl         # 连续搜索工作区
  astar_final_test.jl  # 契约测试 + 场景测试 + 绘图
  test_*.jl            # 可单独运行的数值测试
  benchmark_*.jl       # 状态合并和存储复用基准
  Project.toml         # DataStructures + Plots + Test
  plots/               # 测试写出的 PNG gallery
  OPTIMIZATION_REPORT.md
```

根目录曾经的 `a_star_search.jl` shim 已删除。

## 问题与处理

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **依赖边界** | Pluto + Plots + PlutoUI + 内嵌 Manifest | 搜索核心只用 Julia Base，绘图测试需要 `Plots` |
| **副作用** | include 即 `@show` / `@time` / 画图 / `@bind` | `include` 无副作用；显式 `search_path`；图只在测试写出 |
| **`Node` 相等** | `==(a,b) = hash(a)==hash(b)` | 逐字段比较，哈希包含加速度 |
| **邻居类型** | `neighbors = []` → `Any[]` | `Vector{Node{T}}` |
| **输入契约** | 常量硬编码、几乎不检查 | `SearchLimits` 校验步长、箱体、`a_num`、`v_cruise` |
| **扩展预算** | 无上限，坏极限下可能跑飞 | `max_expansions` 默认 200_000 |

### 节点比较与搜索去重

- 比较两个 `Node` 时，`==` 逐项比较 `(t,s,v,a,j)`。正负零相等，`NaN` 与自身不等。
- 用 `Node` 作 `Dict` 的键或 `Set` 的元素时，`isequal` 和 `hash` 都作用于这五个字段。
  其余字段相同时，`+0.0` 与 `-0.0` 对应两个键，同一字段上的两个 `NaN` 对应一个键。
- [旧版基准实现](../benchmarks/astar_search.jl)用 `SearchKey` 按 `quantize` 得到的
  `(t,s,v,a)` 格子去重，时间取绝对时刻。`GoalExact` 也用 `quantize` 判断到达。
- 当前 `search_path` 用元组作为内部状态键。默认模式按格子去重，时间按距起点的
  步数计算。`optimal=true` 直接用浮点 `(t,s,v,a)`，传入 `edge_feasible` 时再加上 `j`。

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

连续重规划可传入 `workspace=SearchWorkspace()`，在循环外构造一次后复用。
[工作区示例与基准](#连续重规划中的工作区复用)给出了使用方法和测量结果。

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

## Batch S 最小代价核验

默认加权 A* 只保留每个格子的一个代表，侧重搜索速度。`optimal=true`
默认启用一致代价搜索，以浮点状态 `(t, s, v, a)` 为键并按已付代价出队。
传入边谓词时还会在键中保留进入当前节点的 jerk，以区分不同历史。该模式要求
时间和距离权重非负。节点和边谓词必须由传入状态确定。目标判据仍沿用
`GoalHorizon`、`GoalDistance`、`GoalExact`，其中最后一个仍按目标格匹配。

对于这些离散动作和确定性约束，非负边代价保证首次出队的目标具有最小代价。
这不涵盖任意连续控制。该模式不会把相邻浮点状态合并，长时域可能消耗
更多内存和扩展预算。`max_expansions` 对两种模式都有效。

```julia
include("astar/astar_final.jl")
using .JuliaFunAStar
start = Node(0,0,0,0,0)
goal = Node(1,0.5,1,1,1)
lim = SearchLimits(t_step=1.,t_max=1.,s_max=20.,v_max=3.,v_cruise=2.,
                   a_min=-1.,a_max=1.,a_num=3,s_step=10.,v_step=10.,a_step=10.)
fast = search_path(start,goal;lim,goal_mode=GoalDistance)
exact = search_path(start,goal;lim,goal_mode=GoalDistance,optimal=true)
@assert fast.termination == :exhausted
@assert exact.termination == :goal && isapprox(exact.g_cost,2.9)
```

粗网格在这个例子中把原地等待和一步到达的候选合并。等待更便宜，
却无法再前进。另一条两步的时域目标，默认代价为 14，最小代价为 12.5。
可使用 `result.termination` 区分以下结果。

| 值 | 说明 |
| --- | --- |
| `:goal` | 已达到目标，`found=true` |
| `:budget` | 达到扩展上限，尚有未展开的状态 |
| `:exhausted` | 按当前搜索方式已无可展开状态 |
| `:invalid_start` | 起点非有限或越界 |
| `:rejected_start` | 起点被自定义谓词拒绝 |
| `:unknown` | 兼容旧版五参数构造的失败结果，未记录原因 |

[穷举脚本](../benchmarks/astar_optimal.jl)独立生成二至六步的动作序列，
手算运动方程、目标和边代价，再核对两种搜索模式返回的每条路径。
Julia 1.12.6 默认审计结果如下。样本刻意包含很粗的格子和变化的启发式权重，
不能直接推断常规设置的漏解率。

| 模式 | 样本 | 穷举可达 | 默认未找到 | 默认代价更高 | 默认扩展数 | 最小代价扩展数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GoalDistance | 1,000 | 684 | 50 | 163 | 19,896 | 64,940 |
| GoalHorizon | 1,000 | 1,000 | 1 | 255 | 5,778 | 11,470 |
| GoalExact | 1,000 | 702 | 79 | 114 | 41,050 | 132,169 |

最小代价模式的可达性和代价与穷举全部一致，总代价绝对容差为 1e-10。
总扩展数约为默认方式的 3.13 倍。Julia 1.10.12 与 1.12.6 各自增加到
30,000 个场景后仍全部吻合。原有五个基准场景的默认路径、代价及计数
与旧版保持一致。

```sh
julia --startup-file=no benchmarks/astar_optimal.jl
julia --startup-file=no benchmarks/astar_optimal.jl --stress
julia --startup-file=no --project=astar benchmarks/astar_search.jl
```

## Batch Y 前后车连续间距与跟车时距

[`GapConstraint`](clearance.jl) 为每个目标指定固定前后关系。`side=:front`
表示目标在前，跟车速度取自车速度。`side=:rear` 表示目标在后，跟车
速度取目标速度。两种情形统一用下面的有符号余量。跟车速度为负时只保留
固定距离要求。

```text
余量 = 前车位置 − 后车位置 − gap − headway × max(跟车速度, 0)
```

`search_path` 的 `traffic` 参数接受单个约束、元组或向量。搜索会检查
起点和每一条候选边，按 `margin ≥ −atol` 判定，原有两个谓词仍有效。
起点即使已经到达目标也要通过检查，违反任一约束会返回 `:rejected_start`。
默认空元组保留原行为。每个约束对整条路径生效，目标在给定时间坐标上
保持恒加速度，速度过零时仍按该模型运动。

```julia
include("astar/astar_final.jl")
using .JuliaFunAStar
start = Node(0,0,4,0,0)
goal = Node(4,16,4,0,0)
lim = SearchLimits(t_step=0.5,t_max=4.,a_min=-2.,a_max=2.,a_num=5,
                   v_max=8.,v_cruise=4.)
front = GapConstraint(LonActor(9,3); gap=2,headway=1)
back = GapConstraint(LonActor(-8,4); side=:rear,gap=2,headway=0.5)
r = search_path(start,goal;lim,traffic=(front,back),optimal=true)
@assert r.found && path_kinematics_consistent(r.path,lim)
@assert all(c->path_clearance(r.path,c).feasible,(front,back))
@show r.g_cost r.generated r.expanded
@show path_clearance(r.path,front) path_clearance(r.path,back)
```

在这个四秒的时域目标里，前车约束最小余量为 2 米，发生在第 2 条边的
1 秒处。后车约束最小余量为 0 米，发生在第 8 条边的 4 秒处。这里使用
默认的 `GoalHorizon`，终点无需匹配 `goal` 的位置和速度。

### 怎样找到采样点之间的最小值

把不含时距项的余量记为二次式 `q(t)`，跟车速度为一次式 `v(t)`。
时距为非负数 `h` 时，实际余量等于 `min(q(t), q(t) - h*v(t))`。
分别求两个二次式在该区间上的最小值就能得到整体最小值。只需端点和
落在区间内的开口向上的顶点。比如一秒内余量为 `0.2 - t + t²`，
首尾都是 0.2 米，0.5 秒时已经降到 −0.05 米。

`edge_clearance` 同时比较从起点按后继加速度积分出的终点，以及两个
存储节点。返回 `margin`、绝对时间 `time`、候选来源 `source` 与
`feasible`。来源有 `:start`、`:stored_end`、`:integrated_end` 和
`:interior`。`path_clearance` 还返回从 1 开始的边号 `edge`，并列时取
最早一次。单点路径的边号为 0，空路径没有可报告的最小值，会抛出异常。
检查外部路径时仍应调用 `path_kinematics_consistent`。这里仅处理纵向
点模型。车长、横向占据、换道和变换跟车顺序需要另行建模。

普通计算使用相对位置。当数值接近判定阈值、算术溢出或不同时间的最小值
几乎相等时，使用二进制输入的精确有理数重算。即使输出余量舍入到零，
`feasible` 仍可区分严格零容差下的微小负值。搜索仅需判定可行性，
无需在远离阈值时为比较候选时刻而做精确运算。

### 独立核对

[对照算法](../benchmarks/astar_clearance.jl)改用两个物体的绝对坐标，
在跟车速度过零处切段，每段取首、中、尾三点插值后求极值。
运行 `julia --startup-file=no benchmarks/astar_optimal.jl --stress`
可同时核对边的最小余量和三种目标下的搜索。

| Julia | 有理数对照边数 | 端点都合格但内部越界 | 余量最大绝对误差 | 时刻最大绝对误差 | 额外极端样本中可表示的最小值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.10.12 | 20,000 | 76 | 5.69e-14 以内 | 1.78e-15 以内 | 5,449/10,000 |
| 1.12.6 | 20,000 | 80 | 5.69e-14 以内 | 1.78e-15 以内 | 5,390/10,000 |

极端样本的二进制指数从 −1,050 到 1,020。这里只对参考最小值转换到
Float64 后仍有限的样本比较数值和判定。两版 Julia 的随机序列不同。
各版另跑 30,000 个无间距约束和 30,000 个双向约束场景，
`optimal=true` 均与动作序列穷举的可达性和最小代价一致。

以下为 Julia 1.12.6 默认审计中的双向约束部分。仍使用 Batch S 的粗网格
混合分布，因此默认模式会漏解或得到较高代价。所有返回的路径都经过
独立的间距检查。未启用 `traffic` 的五个既有搜索基准仍逐位一致。

| 目标 | 场景 | 穷举可达 | 默认未找到 | 默认代价更高 |
| --- | ---: | ---: | ---: | ---: |
| GoalDistance | 1,000 | 424 | 38 | 83 |
| GoalHorizon | 1,000 | 738 | 25 | 143 |
| GoalExact | 1,000 | 358 | 33 | 63 |

## Batch AG 最小代价搜索的可达范围前瞻

搜索同时支持三种设置。

| 参数 | 存储与优先级 | 适用情况 |
| --- | --- | --- |
| 默认 | 加权 A*，每格一个代表 | 侧重速度，接受格子合并造成的漏解或较高代价 |
| `optimal=true` | 按浮点运动状态去重，按已付代价排列（见 Batch AN） | 一致代价参考 |
| `optimal=true, lookahead=8` | 按已付代价和可证的剩余代价下界排序 | 需要最小离散代价，同时希望减少无效扩展 |

`lookahead` 是向前估计的步数，默认 0。这里的最小代价仅针对给定的
离散动作、非负代价和确定性的状态与边约束。两种最小代价模式均保留
`max_expansions` 和原有三种终点语义。`GoalExact` 仍按格子匹配，
相同最小代价下可能返回不同的路径。

```julia
include("astar/astar_final.jl")
using .JuliaFunAStar
lim = SearchLimits(t_step=1.,t_max=1.,s_max=20.,v_max=3.,v_cruise=2.,
                   a_min=-1.,a_max=1.,a_num=3,s_step=10.,v_step=10.,a_step=10.)
start = Node(0,0,0,0,0)
goal = Node(1,.5,1,1,1)
opts = (;lim,optimal=true,goal_mode=GoalDistance,max_expansions=1)
@assert search_path(start,goal;opts...).termination == :budget
r = search_path(start,goal;opts...,lookahead=1)
@assert r.found && r.path == [start,goal] && r.expanded == 1
```

原地等待的第一步更便宜，但到达时已经没有下一步可用。前瞻在入队前排除
这条分支。若尚未扩展起点就能排除所有可达终点，返回 `:exhausted`。

### 为什么可以排除分支

[前瞻计算](lookahead.jl)以当前状态为起点，用加速度上下限和速度范围
包住下一层的位置与速度，逐层重复。运算顺序与邻居生成器一致，包括速度
截到边界的步骤。计算时放宽 jerk、动作离散化、交通约束和用户谓词。
真实后继只能落在这个范围内。若整个时域内没有一个范围能碰到目标，
当前分支就不可能成功。只查看了部分时域时，会继续保留可能有解的分支。

相邻两个位置区间的最小距离是实际位移绝对值的下界，重叠时取零。
加上时间步代价，逐步累计到最早可能的终点或前瞻深度。加速度、换向、
jerk 的惩罚非负，省略它们仍给出下界。到达实际目标时剩余下界为零。
保留更低代价重新打开状态的能力，避免依赖浮点估计在每条边上都严格单调。
优先队列弹出的第一个目标因此具有最低的可达离散代价。

### 核验和耗时

```sh
julia --startup-file=no benchmarks/astar_optimal.jl --stress
julia --startup-file=no benchmarks/astar_lookahead.jl --stress
julia --startup-file=no benchmarks/astar_guidance.jl
```

[六万组动作穷举](../benchmarks/astar_optimal.jl)每种目标各取 20,000 个
场景，其中一半带前后车约束。前瞻深度 8 和一致代价搜索的可达性、
代价均与穷举相符。两种最小代价方法的返回代价逐例完全相等。
Julia 1.12.6 的节点扩展总数如下。

| 目标 | 无前瞻 | 前瞻 8 步 | 减少 |
| --- | ---: | ---: | ---: |
| 距离 | 1,088,490 | 100,166 | 90.80% |
| 时域 | 213,286 | 112,880 | 47.08% |
| 目标格 | 2,214,485 | 240,781 | 89.13% |
| 合计 | 3,516,261 | 453,827 | 87.09% |

Julia 1.10.12 对应总数从 3,508,586 降到 453,703。
[另外五万组检查](../benchmarks/astar_lookahead.jl)使用小数步长、
偏移时间、大位置坐标和多种代价量级。在 Julia 1.12.6 枚举的
10,060,840 个状态中，判定不可达的 6,791,126 个状态都没有可达终点。
3,228,016 条两端都有估计值的边通过了单调性核对。
1.10.12 也通过了所有五万组，两版的随机输入可能不同。

[耗时基准](../benchmarks/astar_guidance.jl)固定五秒时域，每步半秒，
五种加速度，交错测量两种搜索各九次。下表是 Julia 1.12.6 单线程的
本机中位数，单位为毫秒。

| 场景 | 无前瞻 | 前瞻 8 步 | 比值 |
| --- | ---: | ---: | ---: |
| 时域终点 | 1.430 | 0.096 | 14.96× |
| 指定距离 | 36.165 | 1.495 | 24.19× |
| 指定目标格 | 26.412 | 1.209 | 21.85× |
| 前后车约束 | 12.876 | 1.668 | 7.72× |

还有一个可快速证明不可达的极端场景，扩展数从 72,091 减到 6，
未计入上表。前瞻本身也要计算。范围过宽、目标很近或约束主要来自用户
谓词时，额外计算未必能换来更短耗时。

## Batch AN 最小代价搜索中的等价状态

`optimal=true` 在未传入 `edge_feasible` 时，对相同的浮点位置、时刻、
速度和加速度只保留代价最低的前缀。这个规则同时用于一致代价搜索和
带前瞻的搜索，无需更改调用方式。默认加权 A* 仍按原来的格子搜索。

### 为什么可以减少状态

假设两条路径到达相同的 `(t, s, v, a)`，但最后一步的 jerk 不同。
给定下一步加速度 `b` 后，新的 jerk 为 `(b-a)/t_step`。两条路径的
后继状态、边代价、目标判定和前后车间距都相同。节点谓词 `feasible`
可以检查 jerk，它在比较前缀代价之前就已执行。通过检查后，代价较高的
前缀无法改善任何后续解。返回路径保留所选前缀的实际 jerk。

如果用户传入了边谓词，下一步仍可能读取原来节点的 jerk，此时保留
`(t, s, v, a, j)` 五元组。相邻但不同的浮点状态始终分开处理。
等价最优解中的具体路径、节点计数与固定预算内是否找到解可能改变。

### 独立核对与测量

[整数穷举对照](test_optimal.jl)使用半米位置单位和 1/20 代价单位，
直接枚举六秒内的动作序列，按三种目标、三组距离、有无前车和有无
进入节点的 jerk 条件构造 36 个场景。每个场景都核对前瞻深度 0 和 8。
另一个不可达场景检查状态减少能否在相同扩展预算下证明搜索耗尽。

```sh
julia --startup-file=no --project=astar -e 'include("astar/astar_final.jl"); include("astar/test_optimal.jl")'
julia --startup-file=no --project=astar astar/benchmark_dominance.jl
```

[基准](benchmark_dominance.jl)以始终返回 true 的边谓词保留五元组，
与省略谓词的四元组搜索交错运行，使用 5 秒时域、0.5 秒步长和五种加速度。
下表为 Julia 1.12.6 单线程结果，每格按五元组 → 四元组排列。
分配字节为单次调用的累计分配量，耗时为预热后九次运行的中位数。

| 目标 | 前瞻步数 | 扩展节点 | 分配字节 | 耗时（毫秒） |
| --- | ---: | ---: | ---: | ---: |
| 时域 | 0 | 796 → 712 | 1,542,320 → 691,712 | 1.045 → 0.614 |
| 距离 | 0 | 22,876 → 11,045 | 12,268,976 → 7,288,392 | 30.403 → 8.557 |
| 目标格 | 0 | 24,015 → 11,448 | 12,270,464 → 7,289,880 | 30.130 → 9.167 |
| 目标格及前后车 | 0 | 9,495 → 4,833 | 8,205,032 → 2,695,176 | 16.865 → 5.808 |
| 时域 | 8 | 51 → 51 | 106,016 → 95,136 | 0.064 → 0.055 |
| 距离 | 8 | 1,456 → 1,141 | 1,975,408 → 1,362,088 | 1.678 → 1.150 |
| 目标格 | 8 | 1,340 → 1,028 | 1,538,296 → 642,352 | 1.682 → 1.043 |
| 目标格及前后车 | 8 | 1,339 → 1,027 | 1,538,424 → 642,480 | 2.410 → 1.545 |

八组对照的路径代价逐组相等。耗时受编译器和机器负载影响。
当不同动作序列很少抵达同一浮点状态时，扩展数的收益也会有限。

## 连续重规划中的工作区复用

在同一控制循环里多次调用 `search_path` 时，可以只创建一次
`SearchWorkspace()`。例如下面两次搜索改变了起点、目标和搜索模式。
第一条路径由第一次返回的结果持有，第二次搜索不会改写它。

```julia
include("astar/astar_final.jl")
using .JuliaFunAStar

ws = SearchWorkspace()
lim = SearchLimits(t_step=.5, t_max=4., a_min=-2., a_max=2., a_num=5)
plan1 = search_path(Node(0,0,6,0,0), Node(4,24,6,0,0); lim, workspace=ws)
plan2 = search_path(Node(0,3,6,0,0), Node(4,27,6,0,0);
                    lim, workspace=ws, goal_mode=GoalExact, optimal=true, lookahead=6)
@assert plan1.found && plan2.found
@assert first(plan1.path).s == 0 && first(plan2.path).s == 3
```

工作区共享节点、父索引、代价、关闭标记、候选堆和邻居缓冲区。
加权 A* 的格子索引、最优搜索的四元组索引以及带边谓词的五元组索引
各有一张具体类型的哈希表。每次搜索前清空本次使用的索引和缓冲区，
从新起点重新计算。通过父索引先确定路径长度，再直接填入独立的结果向量。

工作区会保留已申请的容量。极大的搜索后可丢弃工作区，交由垃圾回收器释放。
并发搜索各用一个工作区。回调递归调用或多个任务同时使用同一工作区会抛出
`ArgumentError`。即使回调中途抛出异常，后续仍能重新使用该工作区。
非默认精度可按起点、目标和搜索限制的提升类型构造 `SearchWorkspace{T}()`。

### 重现测试与测量

在仓库根目录运行以下命令。单独的[工作区测试](test_workspace.jl)和
[基准](benchmark_workspace.jl)都无需绘图依赖。

```sh
julia --startup-file=no --project=astar -e 'include("astar/astar_final.jl"); include("astar/test_workspace.jl")'
julia --startup-file=no --threads=1 --project=astar astar/benchmark_workspace.jl
```

同一批四次规划分别从不同位置和速度出发，使用五秒时域、半秒步长和五种
加速度。每次检查路径、代价、终止原因、扩展和生成节点数与无工作区结果
完全一致，并独立核对路径运动学、累计代价和车辆间距。每组预热后交替运行
九轮，统计每批四次调用的累计分配字节中位数，包含结果向量及所有返回路径。

Julia 1.12.6 单线程下测得以下结果。

| 搜索方式 | 扩展节点 | 每次新建（字节） | 复用（字节） | 分配量降幅 |
| --- | ---: | ---: | ---: | ---: |
| 加权 A* | 40 | 125,760 | 4,288 | 96.590% |
| 一致代价 | 44,586 | 28,789,984 | 4,288 | 99.985% |
| 最优搜索，前瞻 8 步 | 4,024 | 2,386,752 | 4,288 | 99.820% |
| 前瞻 8 步，加前后车约束和边谓词 | 2,670 | 1,760,800 | 4,912 | 99.721% |

以上数字衡量预热后新增的分配量，未计入工作区已保留的容量。首次搜索、
工作区扩容以及切换到未使用过的索引模式仍会申请内存。脚本也打印耗时
中位数，便于在目标机器上核对重规划延迟。

## 位置区间重叠时的最小行驶距离

启用 `optimal=true` 且 `lookahead` 为正时，搜索同时计算两种位移下界。原方法用相邻
位置区间的最小距离。随着前瞻层数增加，区间会很快重叠，原下界随之变成零。
例如初速度 12 m/s，每半秒可以选择 −2、0 或 2 m/s²。第 3 层可达位置
的上界为 20.25 m，第 4 层下界为 20 m。虽然这两个区间重叠，同一辆车
在这半秒内仍至少前进 4.25 m。即使连续四秒保持最大制动，也会前进 32 m。

### 浮点下界

[前瞻实现](lookahead.jl)保留邻居生成器的运算顺序。记 `p = v*dt` 和
`q = 0.5*a*dt*dt` 为已按该顺序计算的两项。分别用速度和加速度范围的
端点计算 `p_lo, p_hi, q_lo, q_hi`。在一次实际转移中，先将 `s+p` 舍入到
中间位置，再加上 `q` 舍入到 `s′`。如果直接用 `p_lo+q_lo` 估计正向位移，
可能高估实际代价。例如世界坐标为 1e16 m 时，加上 1 m 后仍能得到原坐标。

为覆盖两次舍入，取中间位置和新位置区间四个端点的最大绝对值 `M`，
在裁剪位置区间之前计算 `δ = 2eps(M)`。对于有限 Float64 端点，每次加法
的舍入误差至多为 `eps(M)`。因此以存储位置的精确差值计，
`s′−s ≥ p_lo−δ+q_lo`，反向则有 `s−s′ ≥ −p_hi−δ−q_hi`。
先对减去余量的结果取 `prevfloat`，避免这次减法向上舍入。
最后一次加减与实际位移作相同的就近舍入，舍入的单调性保留下界。
每一步取以下四项的最大值。

- 零。
- 两个位置区间间的距离。
- 正向界 `prevfloat(p_lo - δ) + q_lo`。
- 反向界 `prevfloat(-p_hi - δ) - q_hi`。

若出现非有限端点、使用其他浮点类型或距离权重为零，只用原有区间界。
距离和时间代价仍按边逐步累加。该改动保留原有的目标、交通约束、节点与
边谓词及重开机制。默认加权搜索和无前瞻的一致代价搜索均不变。对于有
前瞻的搜索，等代价路径的选择以及给定扩展预算下能否到达目标可能改变。

### 与原下界的实测对照

以 `4e98efd` 为基线，使用 Julia 1.12.6 单线程、5 秒时域、0.5 秒步长、
5 种加速度、前瞻 8 步，距离终止上限 90 m。前四行沿用[前瞻基准](../benchmarks/astar_guidance.jl)
的 6 m/s 初速度。最后一行把初速度、巡航速度和目标速度改为 12 m/s，
目标位置改为 60 m，速度上限改为 18 m/s。
每组预热后按交替顺序测量 15 次。两种下界给出的最小代价与无前瞻搜索
逐项相等，路径另核对运动学、累计边代价和连续间距。

| 场景 | 最小代价 | 扩展数（原 → 新） | 新建工作区时的分配字节（原 → 新） | 复用工作区时的分配字节（两者相同） |
| --- | ---: | ---: | ---: | ---: |
| 时域 | 23.6 | 51 → 27 | 117,136 → 31,376 | 1,008 |
| 距离 | 39.475 | 1,141 → 706 | 1,317,752 → 596,528 | 912 |
| 目标格 | 40 | 1,028 → 564 | 596,624 → 396,360 | 1,008 |
| 目标格及前后车 | 40 | 1,027 → 564 | 596,752 → 396,488 | 1,136 |
| 目标格，12 m/s | 70 | 1,306 → 567 | 596,624 → 396,360 | 1,008 |

五次独立调用合计扩展数从 4,553 降到 2,428，减少 46.7%。不复用工作区时，
分配量从 3,224,888 降到 1,817,112 字节，减少 43.7%。这些数值适用于表中
输入。若速度区间很快包含静止状态，额外计算可能无法减少扩展数。

[前瞻测试](test_lookahead.jl)覆盖正向、倒车、超大位置舍入和区间溢出。
可从仓库根目录单独运行数值测试与基准，均无需绘图库。

```sh
julia --startup-file=no --project=astar -e 'include("astar/astar_final.jl"); include("astar/test_lookahead.jl")'
julia --startup-file=no --threads=1 --project=astar benchmarks/astar_guidance.jl
julia --startup-file=no --threads=1 --project=astar benchmarks/astar_lookahead.jl --stress
```
