"""
本地训练四条跟车 / 变道，再把推理轨迹写成图。

    julia --project=e2e e2e/run_drive.jl

图默认写到 `e2e/plots/follow_lanechange.png`。
"""

include(joinpath(@__DIR__, "e2e_final.jl"))
using .JuliaFunE2E
using Random
include(joinpath(@__DIR__, "viz.jl"))

function main(; steps::Int = 8, lr::Real = 5.0f-4, seed::Int = 20260913)
    trained = train_driving!(; steps = steps, lr = lr, rng = MersenneTwister(seed))
    out = plot_driving_inference(trained.model, trained.batch)
    println("losses: ", trained.losses)
    println("plot: ", out)
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
