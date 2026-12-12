# G1 并联踝：Julia 与 Pluto

入口 `parallel_ankle.jl`，只用 Julia 标准库。用 Pluto 打开后拖动 pitch/roll 滑块。

```sh
julia --startup-file=no ankle/test/runtests.jl
julia --startup-file=no ankle/parallel_ankle.jl
```

- `src/ParallelAnkle.jl` 加载杆长闭环、解析 IK、局部 FK、解析 Jacobian、速度、加速度、力矩与反射惯量。单帧计算见 [kinematics.jl](src/kinematics.jl)，批量分析见 [trajectory.jl](src/trajectory.jl)。
- `parallel_ankle.jl`：中文技术分享、交互机构示意、工作空间、正确/错误初始化对照。
- `assets/g1_tendon_primitive.xml`：原 Apache-2.0 tendon 模型派生，去除全部 CAD 网格，添加不参与碰撞/质量计算的基本几何。
- `test/mujoco_check.py`：可选 MuJoCo 4.0.1 模型加载与有限步积分验证，不是实机验证或稳定性证明。

## 约定和限制

小腿局部坐标，SI 单位；`q=[pitch,roll]`，`u=[A,B]`；G 把足端速度映射到电机速度。
IK 先选合法电机范围内最接近 seed 的装配；连续轨迹应传入上一时刻 seed。FK 为局部数学求解，非全局唯一，也不自动检查电机范围或机械挡块。
FK 的 `iterations` 是允许执行的 Newton 更新数，最后一次更新也进行收敛判定。设为 0 时只检查 seed 是否已闭合。FK 和传动矩阵的 `tolerance` 必须有限且为正。
默认名义杆长来自 XML 的 springlength，MuJoCo equality 使用 qpos0 处实际长度，两者有亚微米舍入差。
若需逐位匹配动力学参考态，须用 qpos0 长度重新构造 Geometry；不可混同。
测量挡块多边形不是完整碰撞或实机安全包络。

这是几何/传动实现和教学文档，不含原文全部动态交互场景，不宣称已完成机器人控制或硬件验收。

## 连续采样轨迹分析

`analyze_trajectory(g, times, angles; ankle_velocities=nothing)` 将逐帧逆解、
传动和诊断放在同一个入口。时间单位为秒，角度为弧度，速度为 rad/s。
`angles` 与可选的 `ankle_velocities`、`ankle_accelerations` 都必须是 `2×N` 矩阵，
每列一帧，依次为 pitch、roll。时间向量必须严格递增，输入须有限，
并能在 Float64 中保持有效。错误的矩阵方向、重复时间和非有限输入会直接报错。

在仓库根目录可以运行完整示例，依赖仅为 Julia 标准库。

```sh
julia --startup-file=no ankle/examples/trajectory.jl
```

最小调用如下。

```julia
include("ankle/src/ParallelAnkle.jl")
using .ParallelAnkle
times = [0.0, 0.1, 0.2]
angles = [0.0 0.01 0.02; 0.0 0.01 0.02]
velocities = fill(0.1, 2, 3)
result = analyze_trajectory(g1_geometry(), times, angles;
    ankle_velocities=velocities, ankle_accelerations=zeros(2,3), max_motor_step=0.1)
@assert all(result.valid)
result.motor_positions       # 2×N，A/B 电机角度
result.motor_velocities      # 2×N，J * ankle_velocities
result.motor_accelerations   # 2×N，含传动随姿态变化产生的项
result.transmissions         # 2×2×N，每帧 ∂motor/∂ankle
result.diagnostics           # 每帧的状态、seed 来源和限位标志
```

返回值还包含复制后的 `times`、`ankle_positions` 和以米为单位的
`rod_errors`（`2×N`）。省略姿态速度时 `motor_velocities === nothing`；
不对采样姿态做差分，也不跨失败帧估计速度。
`include_transmission=false` 可省去矩阵存储，奇异性检查仍会执行。

单帧加速度用 `motor_acceleration(g,q,v,a; motors=m)` 求得。省略 `motors`
时使用默认逆解。对杆长向量 `d = 曲柄端位置 - 足端位置` 的闭环方程求两次导数，
得到 `dot(d,d̈) + dot(ḋ,ḋ) = 0`。计算中包含曲柄向心项及 pitch、roll
的混合速度项。关节匀速时，电机加速度仍可能非零。批量输入加速度时必须同时
提供速度，省略加速度则 `motor_accelerations === nothing`。

`max_motor_speed` 和 `max_motor_acceleration` 分别限制电机角速度、角加速度
的绝对值，单位为 rad/s 和 rad/s²。传入非负标量或按 A、B 排列的一对限值。
默认值 Inf 表示不限制。启用有限阈值时必须提供相应关节导数。

逆解首帧使用 `seed`，默认 `[0.0,0.0]`，随后使用上一成功帧的电机角度。
诊断的 `seed_source` 为 `:initial`、`:previous` 或 `:restart`。
任何失败帧都中断延续，下一帧用最初 seed 重新求解并标记 `:restart`。
这使失败前后的两段轨迹可以分别核查，不会把跨缺口的解当作连续结果。

| status | 含义 |
| --- | --- |
| `:ok` | 本帧闭环、限位、传动和所选检查通过 |
| `:unreachable` | 放开电机范围后仍不能满足几何闭环 |
| `:motor_limit` | 有几何解，但受限逆解失败；保留未受限候选供核查 |
| `:mechanical_limit` | 超出已有测量挡块多边形 |
| `:singular` | 标量传动检测到曲柄奇异，或传动矩阵病态 |
| `:branch_jump` | 相邻成功帧的电机变化超过 `max_motor_step` |
| `:closure_error` | 候选的杆长闭环误差超过 1e-8 m 或非有限 |
| `:velocity_overflow` | 提供的姿态速度映射到非有限电机速度 |
| `:acceleration_overflow` | 解析电机加速度非有限 |
| `:motor_speed_limit` | 所给电机角速度阈值被超过 |
| `:motor_acceleration_limit` | 所给电机角加速度阈值被超过 |

`valid` 仅在 `status == :ok` 时为真。诊断的 `motor_limits_ok` 和
`mechanical_limits_ok` 可分别核查范围，几何不可达时前者为 `missing`。
`message` 保留失败原因，`motor_change` 记录相对上一成功帧的最大绝对角差。
有可计算矩阵时，`transmission_condition` 记录最大与最小奇异值之比；
`singularity_tolerance` 默认 1e-8，最小/最大奇异值比不大于该值时拒绝本帧。
曲柄奇异或零最小奇异值记为 Inf，未计算时为 NaN。

不可达帧的电机角和杆长误差为 NaN。有候选解的限位、跳变或奇异帧仍保留
电机角和杆长误差，供核查。所有失败帧的传动矩阵、电机速度及加速度均为 NaN。
`motor_speed_ok` 和 `motor_acceleration_ok` 在未计算对应导数时为 `missing`。
因此不能仅凭电机角有限判断成功。

最近 seed 的分支选择只能约束采样点。可通过正数 `max_motor_step`
限制相邻成功帧的角变化，默认 Inf 不设置此阈值；阈值单位为弧度，不是速度。
接口不证明采样点之间的连续可达性，不进行碰撞检查，也不推断实机性能。

## 从多路点规划到电机分析

可选桥接模块 `src/PlannedAnkle.jl` 提供 `plan_ankle_trajectory`。
它使用现有 TOPICO 求解 pitch/roll 多路点轨迹，沿用包含各轴 jerk 相位边界的
共享采样网格，再将位置、速度和加速度传给 `analyze_trajectory`。模块及示例只依赖
Julia 标准库，不加载绘图环境。已有的 ParallelAnkle/JuliaFunTraj 模块会复用；
单独加载桥接模块时，两个依赖位于 PlannedAnkle 内部。

```sh
julia --startup-file=no ankle/examples/planned_trajectory.jl
julia --startup-file=no ankle/test/planned_trajectory.jl
```

```julia
include("ankle/src/PlannedAnkle.jl")
using .PlannedAnkle
waypoints = [0.12 -0.08 0.0; 0.06 -0.05 0.0]
plan = plan_ankle_trajectory([0.0, 0.0], waypoints;
    dt=0.02, ankle_options=(max_motor_step=0.1,))
@assert plan.success
plan.times                   # 秒，从 0 开始，严格递增
plan.positions               # 2×N，pitch/roll 角度
plan.velocities              # 2×N，关节速度
plan.accelerations           # 2×N，关节加速度
plan.frame_valid             # 逐采样帧的踝分析结果
plan.ankle.motor_positions
plan.ankle.motor_velocities
plan.ankle.motor_accelerations
plan.ankle.transmissions
plan.ankle.diagnostics
plan.mechanical.worst        # 挡块面、最小有符号余量、全局时刻、所在路段
```

`initial` 是长度为 2 的初始姿态，`waypoints` 为 `2×W` 静态路点位置。
初速度和初加速度分别由 `initial_velocity`、`initial_acceleration`
指定，路点速度和加速度分别由同形矩阵 `waypoint_velocities`、
`waypoint_accelerations` 指定，默认均为零。输入和输出均采用 rad、s
及相应导数单位。默认 `sync_mode=SyncPhase`，移动边界沿用规划器的
时间同步回退行为；也可显式传入 `PlannedAnkle.JuliaFunTraj.SyncLimits`。

`limits` 是包含两个 `PlannedAnkle.JuliaFunTraj.Limits` 的向量，
每轴一组固定 V/A/J 盒限值，应用于全部路段。默认数值用于示例计算，
不代表设备额定参数。`dt` 是最大采样间隔，相位边界可使实际间隔更小。
`max_samples` 默认 100000，分配共享网格前先检查样本预算，过细的
采样要求会报 ArgumentError。`ankle_options` 将命名元组传入踝分析；
其中的姿态速度和加速度由规划器生成，不能覆盖。

只有 `success=true` 且 `status=:ok` 才表示全部路段、连续挡块检查和采样帧通过。
`segments` 与 `waypoint_durations` 始终保留原规划结果供复核。
桥接额外调用 `within_limits` 检查候选轨迹，普通盒允许 1e-7 的数值误差，
零宽度 V/A 盒不使用加性容差。

规划失败时 `status=:planning_failed`、`success=false`，
`failure` 标明失败路段，采样数组为空，`ankle === nothing`。
空的 `frame_valid` 不能当作成功。非有限或无效共享时间网格返回
`:rollout_invalid`。若规划成功而踝闭环、限位或传动检查失败，
则返回 `:ankle_invalid`，保留真实采样和逐帧诊断，`failure.frame`
指向第一个失败帧。完整示例包含关节轨迹可规划、踝几何却失效的反例。

### 采样间的挡块检查

`mechanical_margins(plan.segments)` 用 [position_extrema](../traj/OPTIMIZATION_REPORT.md)
逐一检查挡块多边形的六个面。每个面的 `margin` 是 pitch/roll 平面内的有符号
垂直距离，单位 rad，负数表示越界。`worst.time` 是最大越界或最小余量的全局
时刻，不是第一次触及边界的时刻。规划失败、网格无效时 `mechanical === nothing`。

示例中 roll 从 0.221 rad 出发，以 0.2 rad/s 开始、−0.2 rad/s 返回原位。
当 `dt=1` s 时，各采样帧均通过，但 0.35 s 处实际达到 0.26467 rad，
比上限多约 0.00287 rad。此时 `status=:mechanical_violation`，
`failure.segment` 指明路段，`failure.frame === nothing`。细采样也捕捉到
越界时保留 `:ankle_invalid` 与首个失败帧，两种情况的 `mechanical` 一致。
电机位置、速度、加速度、逆解闭合和奇异性仍限于采样点。未验证碰撞、负载或实机。

### CPU 对照

运行 `julia --startup-file=no benchmarks/ankle.jl --compare` 时需本地有提交
`c3363cd`。无 Git 历史可省略参数测当前实现，或传 `--smoke` 快速检查。
脚本在计时前对比电机角、杆长、传动矩阵和速度，并用逆解五点差分核对加速度。
Julia 1.12.6 单线程，4,096 帧，预热后交替测量 12 次，两轮中位数如下。

| 路径 | 耗时 | 累计分配 |
| --- | ---: | ---: |
| c3363cd 位置及速度 | 45.01–49.12 ms | 126.79 MB |
| 位置及速度 | 2.216–2.225 ms | 1.31 MB |
| 位置、速度及加速度 | 2.34–2.43 ms | 1.44 MB |

两轮速度分析分别加快 20.31 和 22.08 倍。加速度与差分的最大绝对差为
1.60×10⁻⁹ rad/s² 以内。数据来自该组平滑、有效的姿态，未测大量失败帧。

## 来源

Kevin Zakka / Qiayuan Liao, https://kzakka.com/closing-the-loop/ 。原模型
https://kzakka.com/closing-the-loop/assets/g1_ankle_models.zip 。模型与代码 Apache-2.0，见 assets/LICENSE 和 NOTICE。
无 CAD 网格再分发。原文文字/插图 CC BY 4.0；本 notebook 使用独立中文讲解与原创 SVG 示意。

## 本次验证（2026-11-17）

Julia 1.12.6 的 502 项测试通过；notebook 脚本完整执行通过；Pluto 1.1.0 实际响应式运行无错误，设置 pitch=-20°、roll=8° 的 bond 后 q 与依赖输出正确更新。SVG 已渲染检查，尚未做浏览器鼠标拖动验收。
MuJoCo 4.0.1 原始坐标对照最大误差 5.55e-17 m；派生模型 1000 步有限值烟雾测试通过，不能据此保证所有状态稳定。

可选 Pluto 回归：在装有 Pluto 的项目下运行 `julia ankle/test/pluto_reactive_check.jl [输出HTML路径]`。HTML 是静态快照，加载界面资源可能需要网络；交互重算需在 Pluto 中打开 `.jl`。
