using Test, SuperVisualMimic, JSON3, LinearAlgebra, Random, Serialization
const SVM = SuperVisualMimic
BLAS.set_num_threads(1)
@testset verbose=true "SuperVisualMimic" begin
    include("depth.jl")
    include("noise.jl")
    include("policy.jl")
    include("actor.jl")
    include("clips.jl")
    include("commander.jl")
    include("sampling.jl")
    include("skeleton.jl")
    include("probe.jl")
    include("optimizer.jl")
    include("training.jl")
    include("causal.jl")
    include("diagnostics.jl")
    include("standing.jl")
    include("gait.jl")
    include("gait_stop.jl")
    include("heading.jl")
    include("recovery.jl")
    include("limited_gait.jl")
    include("recovery_scripts.jl")
    include("balance_eval.jl")
    include("balance_stress.jl")
    include("balance_timing.jl")
    include("balance_endurance.jl")
    include("balance_stops.jl")
    include("balance_deployment.jl")
    include("score.jl")
    include("residual.jl")
    include("checkpoint.jl")
    if isfile(joinpath(SVM.asset_root(),"model.mjb"))
        include("deployment.jl")
    else
        @info "Run scripts/download.jl to enable G1 and parity tests"
    end
end
