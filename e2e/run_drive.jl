"""
本地训练四条跟车 / 变道，再把推理轨迹写成图。

    julia --project=e2e e2e/run_drive.jl

静态图写到 `e2e/plots/follow_lanechange.png`，动画写到 `e2e/plots/follow_lanechange.gif`。
"""

include(joinpath(@__DIR__, "e2e_final.jl"))
using .JuliaFunE2E
using Random
include(joinpath(@__DIR__, "viz.jl"))

function main(; steps::Int = 250, lr::Real = 1.0f-2, seed::Int = 20260913)
    rng = MersenneTwister(seed)
    model = local_driving_pipeline(; rng = rng)
    batch = synthetic_driving_batch(model; rng = rng)
    losses = fit_tracking!(model, batch; steps = steps, lr = lr, steer_weight = 1)
    plot_path = plot_driving_inference(model, batch)
    gif_path = animate_driving_inference(model, batch)
    println("losses: ", losses[1], " -> ", losses[end])
    println("plot: ", plot_path)
    println("gif: ", gif_path)
    return (; plot = plot_path, gif = gif_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
