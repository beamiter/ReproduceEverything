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
