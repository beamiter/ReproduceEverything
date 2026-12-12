# Bicycle 代码归类与优化

## 结论

根目录原先把动力学、约束、采样、可视化与依赖加载揉在 `bicycle.jl` 一条
`include` 链里。`runtests.jl` 为了跑无头测试也必须 `include("bicycle.jl")`，
从而连带加载 `Plots` / `BenchmarkTools` 和交互 demo 代码。

现结构：

```
bicycle/
  bicycle_final.jl      # module JuliaFunBicycle（无 Plots、无 demo）
  model.jl              # MyBicycleModel + BicycleCar
  constraints.jl        # 几何 StageConstraint
  sampler.jl            # 路径投影 + generate_constraints
  viz.jl                # Plots / loop_for_display（可选）
  bicycle_final_test.jl # 无头回归
  OPTIMIZATION_REPORT.md
```

算法与 UPGRADE_ROUNDS 里的输入契约**未改语义**；本轮是归类、解耦与可视化清理。
根目录曾经的 `bicycle.jl` / `runtests.jl` shim 已删除，直接用上表入口。

Round 33 增加 `front_overhang`；Round 41 增加 `wheelbase` / `rear_to_cg` /
`front_to_cg` 与 `sideslip_angle`，并用 δ=0 跨参考系一致性回归。
Round 51 增加 `path_curvature` / `turning_radius`（按参考系给出 `κ = ω/v`）。
Round 62 增加 `yaw_rate(model, v, δ) = v·κ(δ)`，与动力学航向通道一致。
Round 68 增加 `steer_for_curvature`（`path_curvature` 的闭式反函数，三分参考系）。
Round 74 增加 `course_angle`（速度航向，与动力学 `sincos` 参数一致）。
Round 79 增加 `lateral_acceleration = v²·κ`。
Round 84 增加 `steer_for_lateral_acceleration`（`a_y/v² → δ`）。
Round 93 增加 `max_speed_for_lateral_acceleration`（`√(|a_y|/|κ|)` 速度上限）。
Round 102 增加 `steer_for_yaw_rate`（`ω/v → δ`）。
Round 107 增加 `min_turning_radius_for_speed`（`v²/|a_y|` 半径下限）。

## 问题与处理

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **依赖边界** | 无头测试强制加载 Plots | 核心模块只依赖 Altro / TO / RD / StaticArrays / AD |
| **文件散落** | `bicycle_*.jl` + `constraints_sampler.jl` 堆在仓库根 | 全部迁入 `bicycle/`，按职责命名 |
| **入口** | `bicycle.jl` = 依赖 + 四份 include | `bicycle_final.jl` 模块（无根 shim） |
| **`ellipse!`** | 同时画调试矩形和椭圆，矩形点与半轴无关 | 只画椭圆参数曲线 |
| **viz 噪音** | `loop_for_gif` / `loop_for_display` 每步 `@show`、固定 `sleep`/`readline` | 去掉 `@show`；`loop_for_display(; interactive, warm_up, steps)` 可关交互 |
| **测试入口** | `runtests.jl` 复制式挂载整棵树 | `bicycle/bicycle_final_test.jl` |

## 映射

| 原路径 | 现路径 |
| --- | --- |
| `bicycle_model.jl` | `bicycle/model.jl` |
| `bicycle_constraints.jl` | `bicycle/constraints.jl` |
| `constraints_sampler.jl` | `bicycle/sampler.jl` |
| `bicycle_sim.jl` | `bicycle/viz.jl` |
| `runtests.jl`（主体） | `bicycle/bicycle_final_test.jl` |
| `bicycle.jl` | `bicycle/bicycle_final.jl`（根 shim 已删） |

## 使用

```bash
# 无头回归
julia --startup-file=no --compiled-modules=existing --project=. bicycle/bicycle_final_test.jl

# 交互 demo
julia --project=. -e '
  include("bicycle/bicycle_final.jl"); using .JuliaFunBicycle
  include("bicycle/viz.jl"); loop_for_display()'
```

```julia
include("bicycle/bicycle_final.jl")
using .JuliaFunBicycle
prob, opts = BicycleCar(x0, xf, N, tf)
```

## Batch K 椭圆局部坐标与解析梯度

活跃 EllipseConstraint 和 OffsetEllipseConstraint 的 evaluate、evaluate! 与
jacobian! 先旋转世界位置再相减。在中心坐标均为 1e16、旋转角 0.7 rad、
半轴为 2 和 0.75 的椭圆中心，旧实现返回残差 0.75，实际应为 1；
同一点产生了非零梯度。共同平移还会改变带车身偏移的约束值与航向梯度。

现在先计算相对椭圆中心的位置，再加车身偏移并旋转，与 core 的局部坐标
实现保持一致。两种椭圆约束的全部求值与解析梯度入口复用同一坐标计算。
梯度先形成 x′/a，再分阶段除以 a，避免 a² 或 b² 上溢、下溢。
在 1e-200 和 1e200 半轴尺度，原本可表示的梯度曾变成 Inf、NaN 或 0。
1e308 半轴、同尺度坐标的次正规梯度 −2e-308 也保留有效结果。

新增 32 项断言覆盖平移不变性、两种求值入口、普通与带偏移椭圆、
量纲归一化后的有限差分，以及次正规梯度。新增测试在原 constraints.jl
的独立副本上失败 27 项。修复后使用默认 depot 执行
`julia --startup-file=no --compiled-modules=existing --project=bicycle bicycle/bicycle_final_test.jl`，
完整 262 项断言通过，既有动力学和问题构造回归也通过。

本次没有改变椭圆约束定义、求解器或采样策略。局部差值或最终约束本身超出
浮点范围时，仍可能得到非有限结果；本次覆盖的是中间旋转和半轴平方导致的
精度损失，并未增加任意精度求解或扩大模型的有效数值范围承诺。
