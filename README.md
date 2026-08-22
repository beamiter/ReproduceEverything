# juliafun

Experimental bicycle trajectory optimization and geometric constraints built on
Altro.jl and TrajectoryOptimization.jl. The checked-in manifest and project
compatibility target Julia 1.12.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --compiled-modules=existing --project=. runtests.jl
```

`runtests.jl` is headless and checks the bicycle dynamics, analytic constraint
Jacobians against finite differences, custom state-index handling, and invalid
geometry inputs. `--compiled-modules=existing` avoids repeated failed
precompilation attempts from the current RobotDynamics/Altro release line on
Julia 1.12; their source modules still load and the test suite runs normally.
The interactive plotting demo remains available explicitly:

```bash
julia --project=. -e 'include("bicycle.jl"); loop_for_display()'
```
