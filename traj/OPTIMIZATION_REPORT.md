# TOTG / TOPICO 优化进化升级

## 结论

`traj/` 模块 `JuliaFunTraj`（`traj_final.jl`）在既有残余 Newton 七段 S-curve
与多轴同步基础上，按近年 OTG 主线（**Ruckig** RSS 2021、**TopiCo** AIS-Bonn）
补齐了定时同步、越界制动、部分目标与在线查询。

## 本轮学术对齐（2021–2025 OTG / jerk-limited）

| 来源 | 能力 | 本模块落地 |
| --- | --- | --- |
| Ruckig (Berscheid & Kröger, RSS 2021) | 任意目标态；用降低 V/A/J 资源拉长时长；越界初态 brake | `SyncLimits` + `scale_limits` 二分；`brake_to_feasible` |
| TopiCo (AIS-Bonn) | `b_sync_V/A/J` vs `b_sync_W`；部分目标；全局加速度偏置 | `SyncMode`；`topico(...; b_sync_*)`；`NaN` 自由速度；`compensate_global` |
| 经典 TOTG | 8 case × 双极性 bang-coast-bang | `solve_totg` / `newton_solve_case` |
| 工程稳健性 | 解析灵敏度代替纯 FD | `analytic_jacobian!`（失败回退 FD） |

未纳入（体量大 / 与本仓库几何规划正交）：路径约束 TOPP-3rd（IROS 2024 等）、
完整闭式多项式表、Ruckig blocked-interval 全局最短同步证明。

## 统一实现映射

| API | 作用 |
| --- | --- |
| `solve_totg` | 单轴时间最优；可选 brake；`sf.v/a = NaN` 为自由 DoF |
| `solve_totg_timed` | `SyncWait` 末端 dwell；`SyncLimits` 极限缩放；`SyncPhase` 相位拉伸 |
| `synchronize_axes` / `topico` | 多轴同步；TopiCo 风格 `b_sync_V/A/J/W` |
| `brake_to_feasible` | 越界 `(v,a)` 极值 jerk 拉回可行盒 |
| `at_time` | 单轴剖面在线采样（控制周期查询） |
| `scale_limits` | `(0,1]` 缩放 V/A/J 盒 |

## 使用方式

```bash
cd traj
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. traj_final_test.jl
```

```julia
include("traj_final.jl")
using .JuliaFunTraj

lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
tr = solve_totg(PVA(0, 0, 0), PVA(5, 0, 0), lim)
tr2 = solve_totg_timed(PVA(0, 0, 0), PVA(5, 0, 0), lim, profile_duration(tr.profile) + 1;
                       sync_mode = SyncLimits)
```

## 验证

`traj_final_test.jl` 覆盖：运动学、别名/位置回归、极限校验、rest / 非零
终点速度 / 短行程 TOTG、dwell 与 **SyncLimits** 定时、三轴同步、`topico`、
`at_time`、brake、部分目标、`scale_limits`。图在 `traj/plots/`：

* `totg_rest_to_rest.png` / `totg_nonzero_vf.png` / `totg_short_move.png`
* `totg_timed_stretch.png` — rest dwell
* `totg_sync_limits.png` — 非静止终点极限缩放（端点保持）
* `topico_sync_axes.png` / `topico_xy_path.png` / `topico_axis0_pva.png`
