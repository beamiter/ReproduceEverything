"""
跟车 / 变道推理的轨迹图。核心模块不含 Plots，先加载再 include 本文件：

```julia
include("e2e_final.jl")
using .JuliaFunE2E
include("viz.jl")
plot_driving_inference(model, batch)
```
"""

get!(ENV, "GKSwstype", "100")

using .JuliaFunE2E
using Plots

const _SCENE_COLOR = [:steelblue, :darkorange, :seagreen, :crimson]

function _scene_title(kinds, b::Int)
    kind = kinds[b]
    kind === :lane_left && return "lane left"
    kind === :lane_right && return "lane right"
    return b == 1 ? "follow far" : "follow near"
end

"""
    plot_driving_inference(model, batch; path=...) -> String

用 [`infer_driving`](@ref) 的开环结果画四条场景的 xy，以及转角和加速度。
虚线是真值，实线是推理。返回写出的 png 路径。
"""
function plot_driving_inference(
    model,
    batch;
    path::AbstractString = joinpath(@__DIR__, "plots", "follow_lanechange.png"),
)
    pred = infer_driving(model, batch)
    xy = pred["trajectory"]
    actions = pred["actions"]
    H = size(actions, 2)
    t = 1:H
    default(; titlefontsize = 11, guidefontsize = 10, legendfontsize = 7, framestyle = :box)
    panels = map(1:4) do b
        title = _scene_title(batch.kinds, b)
        color = _SCENE_COLOR[b]
        plt = plot(
            batch.gt_xy[1, :, b],
            batch.gt_xy[2, :, b];
            label = "truth",
            color = color,
            linestyle = :dash,
            marker = :circle,
            markersize = 3,
            aspect_ratio = :equal,
            xlabel = "x (m)",
            ylabel = "y (m)",
            title = title,
            legend = :best,
        )
        plot!(
            plt,
            xy[1, :, b],
            xy[2, :, b];
            label = "pred",
            color = color,
            marker = :diamond,
            markersize = 3,
        )
        return plt
    end
    steer = plot(; xlabel = "step", ylabel = "steer (rad)", title = "steer", legend = :outertopright)
    accel = plot(; xlabel = "step", ylabel = "accel (m/s^2)", title = "accel", legend = :outertopright)
    for b = 1:4
        title = _scene_title(batch.kinds, b)
        color = _SCENE_COLOR[b]
        plot!(steer, t, batch.gt_actions[1, :, b]; label = title * " truth", color = color, linestyle = :dash)
        plot!(steer, t, actions[1, :, b]; label = title * " pred", color = color)
        plot!(accel, t, batch.gt_actions[2, :, b]; label = title * " truth", color = color, linestyle = :dash)
        plot!(accel, t, actions[2, :, b]; label = title * " pred", color = color)
    end
    fig = plot(
        panels...,
        steer,
        accel;
        layout = (3, 2),
        size = (1100, 1280),
        plot_title = "follow and lane change",
        margin = 4Plots.mm,
    )
    mkpath(dirname(path))
    savefig(fig, path)
    return path
end
