# juliafun

## 轻量数值核心与持续验证

直接发布 master 时已整合现有模块迁移历史。原 master 的根 `Project.toml` / `Manifest.toml` 和下方模块入口均保留；新增的无第三方运行依赖 API 独立放在 [`core/`](core/)，不会改变原求解器环境。

```sh
julia --startup-file=no --project=core examples/core_demo.jl
julia --startup-file=no --project=core -e 'using Pkg; Pkg.test()'
julia --startup-file=no --project=core scripts/notebook_inventory.jl --check
```

`using JuliaFun`（在 `--project=core` 下）提供 `nearest_segment_index`、`get_line_segments_points`、`bicycle_velocity`、`ellipse_value/ellipse_gradient`、非破坏式状态/路点变换和 `sinusoidal_time_embedding`。它是独立的轻量数学 API，不替代现有 `JuliaFunBicycle/Traj/AStar` 模块。

CI 配置在 Julia 1.10/1.12 运行 core 回归与全仓库语法/Pluto元数据检查；Julia1.12额外运行现役 embedding、diffusion 和 E2E CPU 测试。当前 GitHub 账号账单阻止 Actions 启动，本轮结果来自本地运行。真实求解器、GPU、绘图和完整视觉训练仍需要各自环境验证。

保留的 Pluto 文件及环境见 [现存 notebook 索引](docs/NOTEBOOKS.md)。[原始审计](docs/AUDIT.md) 记录 `39e798b` 在旧main基线上的结果；[master整合说明](docs/MASTER_INTEGRATION.md) 记录目录迁移、兼容处理和本次发布验证。历史基准可用 `julia --project=core benchmarks/sampler.jl` / `benchmarks/regressions.jl` 运行，需完整Git历史；它们不代表现役master规划器的性能。

Experimental bicycle trajectory optimization and geometric constraints built on
Altro.jl and TrajectoryOptimization.jl. The checked-in manifest and project
compatibility target Julia 1.12.

Bicycle sources live in [`bicycle/`](bicycle/) as module `JuliaFunBicycle`
(see [`bicycle/OPTIMIZATION_REPORT.md`](bicycle/OPTIMIZATION_REPORT.md)).

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --compiled-modules=existing --project=. bicycle/bicycle_final_test.jl
```

The bicycle suite is headless and checks dynamics, analytic constraint Jacobians
against finite differences, custom state-index handling, and invalid geometry
inputs. `--compiled-modules=existing` avoids repeated failed precompilation
attempts from the current RobotDynamics/Altro release line on Julia 1.12; their
source modules still load and the test suite runs normally.

Interactive plotting:

```bash
julia --project=. -e '
  include("bicycle/bicycle_final.jl"); using .JuliaFunBicycle
  include("bicycle/viz.jl"); loop_for_display()'
```

## TOTG / TOPICO

Jerk-limited time-optimal trajectories live in [`traj/`](traj/) as module
`JuliaFunTraj`, aligned with Ruckig / TopiCo practice (limit-scaled timed sync,
brake pre-phase, partial targets — see
[`traj/OPTIMIZATION_REPORT.md`](traj/OPTIMIZATION_REPORT.md)).

```bash
julia --project=traj -e 'using Pkg; Pkg.instantiate()'
julia --project=traj traj/traj_final_test.jl
```

Plots from the traj test suite are written to `traj/plots/`.

## A* longitudinal search

Jerk-limited longitudinal A* lives in [`astar/`](astar/) as module
`JuliaFunAStar` (see [`astar/OPTIMIZATION_REPORT.md`](astar/OPTIMIZATION_REPORT.md)).
Fancy scenario plots from the test suite land in `astar/plots/`.

```bash
julia --project=astar -e 'using Pkg; Pkg.instantiate()'
julia --project=astar astar/astar_final_test.jl
```

## Time embedding

Sinusoidal time embeddings live in [`embedding/`](embedding/) as module
`JuliaFunEmbedding`
(see [`embedding/OPTIMIZATION_REPORT.md`](embedding/OPTIMIZATION_REPORT.md)).

```bash
julia --project=embedding embedding/embedding_final_test.jl
```

## Diffusion / rectified flow

Pure rectified-flow kernels live in [`diffusion/diffusion_final.jl`](diffusion/diffusion_final.jl)
(see [`diffusion/OPTIMIZATION_REPORT.md`](diffusion/OPTIMIZATION_REPORT.md)).
Pluto train/sample notebooks remain for interactive GPU work.

```bash
julia --project=diffusion diffusion/diffusion_final_test.jl
```

Extracted-module smoke (no Altro; CPU Flux/Lux OK):

```bash
julia --startup-file=no run_module_tests.jl
```

Runs `astar`, `embedding`, `diffusion`, `traj`, `rl`, `dl`, and `exp`. Bicycle still
needs `--compiled-modules=existing` (see above). E2E stays separate (heavier Flux
graph).

## E2E 跟车 / 变道

共享 BEV 主干和动作快路径在 [`e2e/e2e_final.jl`](e2e/e2e_final.jl)。原有绘图入口只过拟合
四条合成场景（两条跟车、左变道、右变道），再把推理轨迹画出来：

```bash
julia --project=e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=e2e e2e/run_drive.jl
```

静态图写到 `e2e/plots/follow_lanechange.png`，动画写到 `e2e/plots/follow_lanechange.gif`。测试：

```bash
julia --project=e2e e2e/all_tests.jl
```

新增无绘图库的训练、保存和推理示例：

```sh
julia --startup-file=no --project=e2e e2e/run_offline.jl --steps 1200
julia --startup-file=no --project=e2e e2e/run_offline.jl --checkpoint e2e/artifacts/offline/policy.jls --output e2e/artifacts/inference
julia --startup-file=no --project=e2e benchmarks/e2e_training.jl
```

它复用现有 `ActionDecoder` 和路线编码器，仅训练动作残差，输入是明确标注的二维几何合成观测，没有伪造相机数据。每步重新观测、推理并执行首动作；训练/测试场景分离，逐例 CSV 和汇总 TOML 保留路线、简化停车、障碍前停止的独立分母及全部失败。默认输出在 `e2e/artifacts/`，Julia checkpoint 仅加载自己生成且版本兼容的文件。

[阶段报告](docs/E2E_STAGE2.md)记录时序/NaN/初始速度修复、复现结果和官方行为对标依据；[模拟合同](docs/E2E_OFFLINE.md)定义动力学、约束和计分。上述几何模块使用二维合成状态；CARLA视觉闭环入口见下节。这是面向FSD14公开行为能力的独立研究实现，未复刻Tesla模型，尚无动态交通、找空位或倒车泊车能力。

## CARLA 图像策略接入

用户选择的下一阶段主路线为官方 CARLA 0.9.16 Python API、独立 sidecar 和 Julia CNN。策略只读取前视 RGB 与自车速度；reset/step、固定步长、frame ID 对齐、控制包络、teacher 数据隔离和清理接口见 [CARLA 接入说明](docs/CARLA_INTEGRATION.md)。

```sh
julia --project=e2e e2e/run_carla.jl --mode preflight --client-path ../carla-client
python3 -m unittest discover -s e2e/carla -p 'test_*.py'
julia --project=e2e e2e/carla_bridge_test.jl
```

已在官方固定digest的CARLA0.9.16镜像上实际跑通图像→Julia CNN→控制→新图像，完成真实渲染数据训练。恢复训练后验证2/2；保留起点测试正常图像3/4、黑屏0/4、冻结0/4、打乱3/4，全部失败保留。判定仅为60m车道生存，不是路线导航或FSD能力；打乱结果也不支持可靠空间感知结论。实测视频、checkpoint、限制与单命令演示/实验见[实际运行报告](docs/CARLA_RUNTIME_PROOF.md)。


## CARLA 严格视觉路线研究

真实RGB→Julia CNN→车辆控制→新RGB的路线实验见[运行与验收合同](docs/CARLA_ROUTE_STAGE.md)。新增按地图/道路隔离、导航条件、静态障碍停车、严格路线终点判定及固定控制/速度-only/图像消融；旧[车道生存结果](docs/CARLA_RUNTIME_PROOF.md)采用里程判据，不能当作导航能力证据。新实验只本地保存录像，不涉及实车。


## 单道路图像纠偏

[单道路恢复合同与结果](docs/CARLA_RECOVERY_STAGE.md)在固定Town01路段实际验证RGB→Julia策略→执行器→新RGB反馈，并比较黑屏/冻结/空间打乱和简单控制；它不代表跨道路或FSD能力。已安装官方CARLA镜像、wheel和Julia环境后：

```sh
python3 e2e/carla/recovery_experiment.py --client-path ../carla-client --road-catalog e2e/carla/scenarios/recovery-road.json --output ../carla-recovery-evidence/reproduce
```

输出目录必须为空；全部录像只本地保存。按冻结合同，验证未达7/7时最多再做一轮训练场景DAgger/训练，仍失败则不运行新保留集。


## 未见道路与弯道研究

[道路迁移合同与失败分析](docs/CARLA_ROAD_STAGE.md)保留单道路成功baseline，增加实际地图道路/出口隔离、曲线teacher几何修正、非路口lane-invasion失败、有限多道路训练和DAgger。当前两轮验证1/6、0/6，未运行新保留集，不能宣称泛化提升；候选模型不替代已通过的单道路版本。全部新录像/权重只在本地保存。
