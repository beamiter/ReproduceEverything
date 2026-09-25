# Bicycle trajectory optimization (Altro / TrajectoryOptimization)

Layout after the unify pass:

| path | role |
| --- | --- |
| `bicycle_final.jl` | module `JuliaFunBicycle` (no Plots, no demos) |
| `model.jl` | bicycle kinematics + `BicycleCar` |
| `constraints.jl` | geometric stage constraints |
| `sampler.jl` | path sampling + `generate_constraints` |
| `viz.jl` | Plots helpers / interactive loops |
| `bicycle_final_test.jl` | headless regression suite |
| `OPTIMIZATION_REPORT.md` | this rewrite’s notes |

```bash
julia --startup-file=no --compiled-modules=existing --project=. bicycle/bicycle_final_test.jl
julia --project=. -e '
  include("bicycle/bicycle_final.jl"); using .JuliaFunBicycle
  include("bicycle/viz.jl"); loop_for_display()'
```
