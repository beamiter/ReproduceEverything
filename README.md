# juliafun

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

共享 BEV 主干和动作快路径在 [`e2e/e2e_final.jl`](e2e/e2e_final.jl)。本地入口只过拟合
四条合成场景（两条跟车、左变道、右变道），再把推理轨迹画出来：

```bash
julia --project=e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=e2e e2e/run_drive.jl
```

静态图写到 `e2e/plots/follow_lanechange.png`，动画写到 `e2e/plots/follow_lanechange.gif`。测试：

```bash
julia --project=e2e e2e/e2e_final_test.jl
```
