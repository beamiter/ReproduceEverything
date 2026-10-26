# JuliaFun 数值核心

本包独立于仓库根的求解器环境，要求Julia1.10或以上，没有第三方运行依赖。现役车辆、轨迹、规划、学习模块保留在各自目录；本包提供独立的纯数值API。

从仓库根运行：

```sh
julia --startup-file=no --project=core examples/core_demo.jl
julia --startup-file=no --project=core -e 'using Pkg; Pkg.test()'
```

`using JuliaFun` 导出：

- Geometry：`nearest_segment_index`、`get_line_segments_points`、`revise_id`；真实投影距离选段，保留`[x1,y1,x2,y2,length]`记录。
- Vehicle：`bicycle_velocity`、`ellipse_value`、`ellipse_gradient`；弧度制，椭圆内部残差为正。
- Trajectory：`compensate_global`、`evolve_waypoints`、`rotate_state`、`simplify_setp`、`construct_setp_struct`；非破坏式返回，旋转沿原接口的顺时针约定。
- Learning：`sinusoidal_time_embedding`；输入`1×batch`，输出`emb_dim×batch`，维数为至少2的偶数。

数值边界：路点演化在运算前将整数输入提升为浮点，避免整数乘法和时间平方溢出；椭圆整数坐标先安全求差再转换为浮点，保留大坐标间的小距离，梯度采用分步除法，避免半轴平方导致的中间溢出或下溢。椭圆坐标、中心与角度必须有限，半轴必须有限且为正。

边界选段保留普通平方距离快路径，极小或极大尺度采用归一化方向和更宽的距离比较值，避免把不同距离都算成零或 Inf。大整数端点不会先转 Float64 再相减；当记录无法精确保留端点时，输出提升到 BigFloat。整条折线的端点必须能用当前 BigFloat 精度表示，否则明确报错；可在 `setprecision(BigFloat, 512) do ... end` 中为更大的整数指定精度。

完整形状、错误输入和类型约定见各函数docstring。包加载不会训练、读取外部数据或打开绘图。core通过不代表原生求解器、GPU、自动微分或所有模块集成已通过；参见[master整合说明](../docs/MASTER_INTEGRATION.md)。
