# JuliaFun 数值核心

本包独立于仓库根的求解器环境，要求Julia1.10或以上，没有第三方运行依赖。现役车辆、轨迹、规划、学习模块保留在各自目录；本包提供独立的纯数值API。

从仓库根运行：

```sh
julia --startup-file=no --project=core examples/core_demo.jl
julia --startup-file=no --project=core -e 'using Pkg; Pkg.test()'
```

`using JuliaFun` 导出：

- Geometry：`nearest_segment_index`、`get_line_segments_points`、`revise_id`；真实投影距离选段，保留`[x1,y1,x2,y2,length]`记录。
- Vehicle：`bicycle_velocity`、`bicycle_step`、`bicycle_rollout`、`ellipse_value`、`ellipse_gradient`；弧度制，椭圆内部残差为正。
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

### 数值边界

路点演化在运算前将整数输入提升为浮点，避免整数乘法和时间平方溢出；椭圆整数坐标先安全求差再转换为浮点，保留大坐标间的小距离，梯度采用分步除法，避免半轴平方导致的中间溢出或下溢。椭圆坐标、中心与角度必须有限，半轴必须有限且为正。

边界选段保留普通平方距离快路径，极小或极大尺度采用归一化方向和更宽的距离比较值，避免把不同距离都算成零或 Inf。大整数端点不会先转 Float64 再相减；当记录无法精确保留端点时，输出提升到 BigFloat。整条折线的端点必须能用当前 BigFloat 精度表示，否则明确报错；可在 `setprecision(BigFloat, 512) do ... end` 中为更大的整数指定精度。

完整形状、错误输入和类型约定见各函数docstring。包加载不会训练、读取外部数据或打开绘图。core通过不代表原生求解器、GPU、自动微分或所有模块集成已通过；参见[master整合说明](../docs/MASTER_INTEGRATION.md)。
