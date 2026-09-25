#!/usr/bin/env julia
# Headless suites for extracted modules (no Altro / no GPU required for most).
# Usage: julia --startup-file=no run_module_tests.jl

const ROOT = @__DIR__

function _run(label, project, script)
    println("==> ", label)
    run(`$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(ROOT, project)) $(joinpath(ROOT, script))`)
end

_run("astar", "astar", "astar/astar_final_test.jl")
_run("embedding", "embedding", "embedding/embedding_final_test.jl")
_run("diffusion", "diffusion", "diffusion/diffusion_final_test.jl")
_run("traj", "traj", "traj/traj_final_test.jl")
_run("rl", "rl", "rl/rl_final_test.jl")
_run("dl", "dl", "dl/transformer_final_test.jl")
_run("exp", "exp", "exp/exp_final_test.jl")
println("run_module_tests: all suites passed")