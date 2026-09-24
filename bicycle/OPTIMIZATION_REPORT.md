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
  bicycle_final_test.jl # 原 runtests 主体
  OPTIMIZATION_REPORT.md
bicycle.jl              # 兼容入口：核心 + viz
runtests.jl             # 薄包装 → bicycle/bicycle_final_test.jl
```

算法与 UPGRADE_ROUNDS 里的输入契约**未改语义**；本轮是归类、解耦与可视化清理。

## 问题与处理

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **依赖边界** | 无头测试强制加载 Plots | 核心模块只依赖 Altro / TO / RD / StaticArrays / AD |
| **文件散落** | `bicycle_*.jl` + `constraints_sampler.jl` 堆在仓库根 | 全部迁入 `bicycle/`，按职责命名 |
| **入口** | `bicycle.jl` = 依赖 + 四份 include | `bicycle_final.jl` 模块；根 `bicycle.jl` 仅作 demo shim |
| **`ellipse!`** | 同时画调试矩形和椭圆，矩形点与半轴无关 | 只画椭圆参数曲线 |
| **viz 噪音** | `loop_for_gif` / `loop_for_display` 每步 `@show`、固定 `sleep`/`readline` | 去掉 `@show`；`loop_for_display(; interactive, warm_up, steps)` 可关交互 |
| **测试入口** | `runtests.jl` 复制式挂载整棵树 | `runtests.jl` 转调 `bicycle/bicycle_final_test.jl` |

## 映射

| 原路径 | 现路径 |
| --- | --- |
| `bicycle_model.jl` | `bicycle/model.jl` |
| `bicycle_constraints.jl` | `bicycle/constraints.jl` |
| `constraints_sampler.jl` | `bicycle/sampler.jl` |
| `bicycle_sim.jl` | `bicycle/viz.jl` |
| `runtests.jl`（主体） | `bicycle/bicycle_final_test.jl` |
| `bicycle.jl` | `bicycle/bicycle_final.jl` + 根 shim |

## 使用

```bash
# 无头回归（与 CI 相同）
julia --startup-file=no --compiled-modules=existing --project=. runtests.jl

# 或直接
julia --startup-file=no --compiled-modules=existing --project=. bicycle/bicycle_final_test.jl

# 交互 demo
julia --project=. -e 'include("bicycle.jl"); loop_for_display()'
```

```julia
include("bicycle/bicycle_final.jl")
using .JuliaFunBicycle
prob, opts = BicycleCar(x0, xf, N, tf)
```
