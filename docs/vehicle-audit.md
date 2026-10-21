# 车辆模型和约束审计

> 历史记录：本文针对原main基线16404ed及本地交付39e798b；master后续已有模块迁移，当前路径与验证范围以[master整合说明](MASTER_INTEGRATION.md)为准。

本轮仅修复可独立证明的运动学与约束计算错误，保留 `MyBicycleModel5`、
`MyBicycleModel6` 和原约束类型/调用接口。通用数学函数位于
`src/vehicle.jl` 的 `VehicleHelpers` 模块；原文件实际调用同一实现。

## 确定问题与修复

| 原问题 | 修复与验证 |
| --- | --- |
| CG 模型使用 `atan(lr * δ, L)`，将转角错误地当作其正切；非小转角时产生系统误差 | 改为 `atan(lr * tan(δ), L)`；5/6 状态模型复用 `bicycle_velocity`。覆盖正负速度、正负转角和三种参考点 |
| 椭圆位置梯度使用 `x′/a`、`y′/b`，遗漏链式法则中的第二个半轴因子 | 改为 `x′/a²`、`y′/b²`，与旋转坐标系雅可比相乘 |
| 偏置椭圆的 θ 梯度同时存在半轴因子和旋转偏置符号错误 | 从世界坐标梯度计算 `l * (-sin(θ) * gx + cos(θ) * gy)` |
| 椭圆残差总是分配 `Float64` 向量，破坏 Float32 / 自动微分标量类型 | 由输入及约束标量运算推导输出类型；构造约束时也将 a/b 纳入类型提升 |
| 椭圆允许零/负半轴，模板参数 P 与向量长度缺少一致性检查 | 构造时检查等长及正、有限半轴；独立数学核同样拒绝无效半轴 |
| `OffsetLinearConstraint.evaluate!` 只把局部 c 重新绑定，不写调用者传入的数组 | 逐行直接写入已有缓冲区，保持返回 `nothing` |
| `copy(::OffsetLinearConstraint)` 的 S 没有绑定，调用失败 | 复制矩阵/向量并保留原 sense 值 |
| 两个线段约束的解析雅可比总写第 1/2/3 列，忽略自定义 inds | 根据 `con.inds` 写列；覆盖上下边界和非连续状态索引 |
| 解析雅可比未清除其他列，复用非零缓冲区可残留旧值 | 每个实现先清零，再写非零项；使用全 99 的缓冲区回归测试 |

车辆构造器额外拒绝非有限 L/lr 和负 lr。没有改变前/后轴模型的原公式。

## 执行证据

执行环境为本机已有 Julia 1.12.6，未安装软件或依赖；depot 写入 `/tmp`。
`test/test_vehicle.jl` 共 198 项检查通过：运动学 86、椭圆数值 60、生产约束
方法数学适配 45、生产模型 quote 块 6、quote 块数量 1。

回归测试直接读取 `bicycle_constraints.jl` 中的 `RD.evaluate`、
`RD.evaluate!`、`RD.jacobian!` 和 copy 方法，再用窄化的存储/分派适配器执行；
它们不是另写一份待测公式。模型测试执行 `bicycle_model.jl` 中实际的两个
`body = quote` 块。这不等同于 RobotDynamics/Altro 的端到端集成验证。

原版基线 `16404ed96283379f67693bb27411867f05fcdb49` 与修复版使用相同中心差分
`h = 1e-6`，以下是解析雅可比相对数值雅可比的最大绝对误差：

| 方法 | 原版误差 | 修复后误差 |
| --- | ---: | ---: |
| EllipseConstraint | 3.2724739614692293 | 7.614930908061979e-10 |
| OffsetEllipseConstraint | 15.039194678449554 | 2.3447803698672942e-9 |
| LineSegmentConstraint，自定义 inds | 0.8 | 1.990401177209833e-10 |

具体 fixture 与测试一致：状态 `[0.4, -9, -0.3, 8, 0.6, 3]`；椭圆中心
x=`[0.1,-0.2]`、y=`[0.2,0.1]`、a=`[2,0.6]`、b=`[0.4,3]`、
ψ=`[0.7,-0.9]`，偏置长度 2，索引 `[1,3]` / `[1,3,5]`。
线段为 `[0 0 3 4 5; 1 -2 5 1 5]`，距离 1.1、side=`:lower`、索引 `[1,3]`。

同一偏置线性约束 `A=[1 2;-3 4]`、`b=[0.4,0.8]`、l=2、
inds=`[1,3,5]`，原版保留传入的 `[NaN,NaN]`；修复后写入
`[3.3092411233994983,-3.6348739022977874]`，与非原地输出一致。
CG 样例 θ=0.4、δ=-0.5、v=7、L=2.7、lr=1.5，原版速度分量相对
正确运动学公式的最大绝对误差为 0.16489108750687176；修复版通过独立公式校验。

包入口整合后可运行 `julia --project=. --startup-file=no test/runtests.jl`。
本模块也可独立执行：

```julia
using Test
module JuliaFun
include("src/vehicle.jl")
using .VehicleHelpers
export bicycle_velocity, ellipse_value, ellipse_gradient
end
using .JuliaFun
include("test/test_vehicle.jl")
```

## 剩余边界

当前环境没有 RobotDynamics、TrajectoryOptimization、Altro 完整依赖；没有运行
自动微分框架、求解器收敛、绘图或完整车辆仿真。保留这些验证边界，不能由数学
适配测试推断完整优化结果已经改善，也不作运行速度提升声明。
