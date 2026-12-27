# JuliaFun 数值核心

本包独立于仓库根的求解器环境，要求Julia1.10或以上，没有第三方运行依赖。现役车辆、轨迹、规划、学习模块保留在各自目录；本包提供独立的纯数值API。

从仓库根运行：

```sh
julia --startup-file=no --project=core examples/core_demo.jl
julia --startup-file=no --project=core -e 'using Pkg; Pkg.test()'
```

`using JuliaFun` 导出：

- Geometry：`nearest_segment_index`、`get_line_segments_points`、`revise_id`；真实投影距离选段，保留`[x1,y1,x2,y2,length]`记录。
- Vehicle 提供 `bicycle_velocity`、`bicycle_step`、`bicycle_step_jacobian`、`bicycle_rollout`、`bicycle_rollout_pullback`、`bicycle_rollout_pullback!`、`ellipse_value`、`ellipse_gradient`。角度用弧度，椭圆内部残差为正。
- Trajectory：`compensate_global`、`evolve_waypoints`、`rotate_state`、`simplify_setp`、`construct_setp_struct`；非破坏式返回，旋转沿原接口的顺时针约定。
- Learning：`sinusoidal_time_embedding`；输入`1×batch`，输出`emb_dim×batch`，维数为至少2的偶数。

### 自行车模型的单步和多段推演

每条指令为前轮转角、参考点有符号速度和持续时间 `(δ, v, dt)`。例如，先直行两米，再左转四分之一圈，最后倒车一米。

```julia
using JuliaFun

initial = (0, 0, 0)
commands = [(0, 2, 1), (π/4, π, 1), (0, -1, 1)]
path = bicycle_rollout(initial, commands; L=2)
@assert collect(path[end]) ≈ [4, 1, π/2]
@assert bicycle_step(initial, commands[1]...; L=2) == path[2]

# 直接用各时刻的车身位姿采样边界，前轴相对后轴前移两米
rear, front = get_line_segments_points([0, 5, 5], [-1, -1, 4], path; l=2)
```

- `ref=:rear`、`:cg`、`:front` 分别表示后轴、质心和前轴。位置与速度必须使用同一参考点。航向 `θ` 始终指车身朝向，允许累计超过一圈。
- 每段保持转角和速度恒定，按圆弧中点方向计算弦长，直行时取极限值。持续时间须非负，倒车用负速度。输入必须是有限、非布尔实数。
- `bicycle_rollout` 接受元组或向量组成的指令序列，返回初始位姿及每段末端的 `(x, y, θ)`，包括零时长指令。所有指令、初始位姿和车辆尺寸一起决定浮点精度。全程使用 `Float32` 时也要显式传入 `L=2.7f0, lr=1.5f0`。
- 边界采样仅检查返回的离散位姿。它无法排除两个采样点之间发生接触的可能。

### 轨迹优化的离散线性化

`bicycle_step_jacobian` 同时计算下一时刻的位姿和解析雅可比矩阵。两个矩阵的行都按末端 `(x, y, θ)` 排列。`A` 的列对应初始位姿，`B` 的列对应转角、速度、持续时间。固定步长时使用 `B[:, 1:2]`，优化每段的时长时保留第三列。

```julia
using JuliaFun

state = (0.0, 0.0, 0.0)
(; next, A, B) = bicycle_step_jacobian(state, 0.0, 4.0, 1.0; L=2)
# 转角增加 0.001 弧度，用一阶近似预测末端位姿
estimate = collect(next) + B * [0.001, 0, 0]
@assert estimate ≈ [4.0, 0.004, 0.002]
```

直行附近通过级数计算弦长的导数。零速度时仍可计算速度灵敏度，零时长时 `B[:, 3]` 是对应参考点的瞬时速度和车身角速度。每次求导都固定车身尺寸与参考点。

### 哪段转向最影响终点

后轴先后直行两段，每段 2 m。分别给两段的转角增加 0.001 rad，终点横向位移的一阶预测分别为 3 mm 和 1 mm。第一段结束时的航向偏差会在第二段继续产生横移。

```julia
using JuliaFun

start = (0., 0., 0.)
commands = [(0., 2., 1.), (0., 2., 1.)]
g = bicycle_rollout_pullback(start, commands, (0, 1, 0); L=2)
@assert g.final == (4, 0, 0)
@assert g.initial == (0, 1, 4)
@assert first.(g.controls) == [3, 1]

# 复用同一块存储，改求终点 x 坐标对各段指令的梯度
gx = bicycle_rollout_pullback!(g.controls, start, commands, (1, 0, 0); L=2)
@assert gx.controls == [(0, 1, 2), (0, 1, 2)]
```

第三个输入是标量目标对末端 `(x, y, θ)` 的梯度，按推演精度转换。上例的 `(0, 1, 0)` 选取末端 y。若目标为到指定点距离平方的一半，传入 `(x - x_goal, y - y_goal, 0)`。`initial` 是对初始位姿的梯度，`controls[i]` 是对第 i 段转角、速度和时长的梯度。

算法先在输出向量里保存每段起点，再倒序用单步解析导数计算 `B' * λ` 和 `A' * λ`。前者覆盖该段的起点，后者传给上一段。计算量随段数线性增长。`!` 版本复用 `Vector{NTuple{3,T}}`，其中 `T` 为推演的浮点类型。缓冲区长度须等于指令数，不能与任何输入共用存储。需要保留上一轮梯度时先复制它。

### 同时考虑沿途误差

给 `stage_gradients` 传入每个位姿的局部代价对 `(x, y, θ)` 的梯度，就能一次反传整条轨迹。例如，仍然直行两段，希望两段结束时后轴中心都比当前路线向左偏移 1 m，即 `y = 1`。把各节点横向误差平方和的一半作为代价。

```julia
using JuliaFun

start = (0., 0., 0.)
commands = [(0., 2., 1.), (0., 2., 1.)]
path = bicycle_rollout(start, commands; L=2)
target_y = [0., 1., 1.]
stage_gradients = [(0., p[2] - goal, 0.) for (p, goal) in zip(path, target_y)]
g = bicycle_rollout_pullback(start, commands, (0, 0, 0); L=2, stage_gradients)
@assert g.initial == (0, -2, -6)
@assert first.(g.controls) == [-4, -1]
```

两种接口都要求 `stage_gradients` 与 `path` 等长。第 1 项只影响初始位姿梯度，第 i+1 项对应第 i 段结束时的位姿。零时长指令也保留节点。最后一项与单独传入的 `terminal` 相加，上例已计入末端代价，所以 `terminal` 传零。如果代价还直接依赖转角、速度或时长，需另加这部分偏导数。

运行 `julia --startup-file=no --project=core benchmarks/bicycle_pullback.jl` 可[复核两类代价](../benchmarks/bicycle_pullback.jl)。在 Julia 1.12.6 单线程的一次测试中，10,000 段 Float64 指令只计末端代价时，三种写法的最大梯度绝对差为 7.11 × 10⁻¹⁵。再加上 10,001 个节点的横向坐标均方值的一半，最大绝对差为 9.09 × 10⁻¹³。下表给出预热后 31 次耗时的中位数和单次新增堆分配量，不含节点梯度的准备时间。耗时会随机器和负载变化。

| 计算方式 | 仅末端 | 末端与沿途 | 每次堆分配（两类相同） |
| --- | ---: | ---: | ---: |
| 逐段保存 `bicycle_step_jacobian` 矩阵再反传 | 3.95 ms | 4.91 ms | 6,640,224 B |
| `bicycle_rollout_pullback` | 1.55 ms | 1.56 ms | 240,072 B |
| `bicycle_rollout_pullback!` 复用输出 | 1.45 ms | 1.57 ms | 0 B |

### 数值边界

路点演化在运算前将整数输入提升为浮点，避免整数乘法和时间平方溢出；椭圆整数坐标先安全求差再转换为浮点，保留大坐标间的小距离，梯度采用分步除法，避免半轴平方导致的中间溢出或下溢。椭圆坐标、中心与角度必须有限，半轴必须有限且为正。

边界选段保留普通平方距离快路径，极小或极大尺度采用归一化方向和更宽的距离比较值，避免把不同距离都算成零或 Inf。大整数端点不会先转 Float64 再相减；当记录无法精确保留端点时，输出提升到 BigFloat。整条折线的端点必须能用当前 BigFloat 精度表示，否则明确报错；可在 `setprecision(BigFloat, 512) do ... end` 中为更大的整数指定精度。

完整形状、错误输入和类型约定见各函数docstring。包加载不会训练、读取外部数据或打开绘图。core通过不代表原生求解器、GPU、自动微分或所有模块集成已通过；参见[master整合说明](../docs/MASTER_INTEGRATION.md)。
