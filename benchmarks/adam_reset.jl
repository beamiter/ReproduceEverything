# Bounded CPU Adam reset comparison; no training or saved data is required.
# Run: julia --startup-file=no --project=diffusion benchmarks/adam_reset.jl
# Quick path/semantics check: append --smoke (small model, one measurement).
# The reference retains the previous temporary-optimizer allocation so this
# measures resetting existing moments, not a different optimization algorithm.
using Random, Statistics
include(joinpath(@__DIR__, "..", "diffusion", "diffusion_final.jl"))
using .JuliaFunDiffusion

function previous_reset!(model, opt; kwargs...)
    fresh = init_adam(model; kwargs...)
    length(opt.layers) == length(model.layers) ||
        throw(ArgumentError("Adam state / model layer count mismatch"))
    for i in eachindex(opt.layers)
        size(opt.layers[i].mW) == size(model.layers[i].W) ||
            throw(ArgumentError("Adam state / model weight shape mismatch at layer $i"))
        opt.layers[i].mW .= 0
        opt.layers[i].vW .= 0
        opt.layers[i].mb .= 0
        opt.layers[i].vb .= 0
    end
    opt.β1 = fresh.β1
    opt.β2 = fresh.β2
    opt.ε = fresh.ε
    opt.step = 0
    return opt
end

all(==("--smoke"), ARGS) || throw(ArgumentError("only --smoke is supported"))
const SMOKE = "--smoke" in ARGS
const TRAJ_DIM = SMOKE ? 16 : 256
const COND_DIM = SMOKE ? 2 : 8
const HIDDEN_DIM = SMOKE ? 16 : 256
const TIME_DIM = SMOKE ? 4 : 32
const HIDDEN_LAYERS = SMOKE ? 1 : 3
const SEED = 31
const WARMUPS = SMOKE ? 1 : 3
const REPEATS = SMOKE ? 1 : 20

model = FlowVectorField(TRAJ_DIM, COND_DIM; hidden_dim=HIDDEN_DIM,
                       time_emb_dim=TIME_DIM, n_hidden=HIDDEN_LAYERS,
                       rng=MersenneTwister(SEED))
previous = init_adam(model)
updated = init_adam(model)
for opt in (previous, updated)
    opt.step = 7
    for state in opt.layers, array in (state.mW, state.vW, state.mb, state.vb)
        fill!(array, 1f0)
    end
end
previous_reset!(model, previous)
init_adam!(model, updated)
@assert all((a.mW, a.vW, a.mb, a.vb) == (b.mW, b.vW, b.mb, b.vb)
            for (a, b) in zip(previous.layers, updated.layers))
@assert (previous.β1, previous.β2, previous.ε, previous.step) ==
        (updated.β1, updated.β2, updated.ε, updated.step)
println("Julia=", VERSION, " threads=", Threads.nthreads(), " cpu=", Sys.CPU_NAME,
        " traj_dim=", TRAJ_DIM, " cond_dim=", COND_DIM, " hidden_dim=", HIDDEN_DIM,
        " time_dim=", TIME_DIM, " hidden_layers=", HIDDEN_LAYERS,
        " seed=", SEED, " warmups=", WARMUPS, " repeats=", REPEATS,
        " statistic=median dtype=Float32 reset_outputs_equal=true")
for (name, run, opt) in (("previous_temporary_optimizer", previous_reset!, previous),
                         ("current_reused_moments", init_adam!, updated))
    for _ in 1:WARMUPS
        run(model, opt)
    end
    local timings = [@elapsed run(model, opt) for _ in 1:REPEATS]
    local bytes = @allocated run(model, opt)
    println(name, " median_ms=", 1000median(timings), " allocated_bytes=", bytes)
end
