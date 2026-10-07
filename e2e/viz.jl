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
    actions = pred["actions"]
    rolled = _matched_rollout(model, batch, actions)
    xy = rolled.xy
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

"推理动作和真值用同一初速滚动，动画里的车才和虚线是同一条运动学。"
function _matched_rollout(model, batch, actions)
    B = size(actions, 3)
    v0 = Float32.(vec(batch.velocity[1, end, :]))
    state0 = vcat(zeros(Float32, 3, B), reshape(v0, 1, B))
    kin = BicycleKinematics(; dt = model.dt, wheelbase = model.wheelbase)
    return rollout_actions(actions; kinematics = kin, state0 = state0)
end

"后轴在原点，车头朝局部 +x。返回闭合多边形。"
function _car_shape(x::Real, y::Real, θ::Real; length::Real = 4.4, width::Real = 1.8, rear::Real = 1.0)
    c, s = cos(θ), sin(θ)
    local_xy = (
        (length - rear, width / 2),
        (length - rear, -width / 2),
        (-rear, -width / 2),
        (-rear, width / 2),
    )
    xs = [x + c * px - s * py for (px, py) in local_xy]
    ys = [y + s * px + c * py for (px, py) in local_xy]
    return Shape(xs, ys)
end

"把离散轨迹补上出发点，再按连续步长 s ∈ [0, H] 线性插值。"
function _pose_at(xy, heading, b::Int, s::Real)
    H = size(xy, 2)
    s = clamp(Float64(s), 0.0, Float64(H))
    i1 = floor(Int, s)
    α = s - i1
    x0, y0, θ0 = i1 == 0 ? (0.0, 0.0, 0.0) : (xy[1, i1, b], xy[2, i1, b], heading[1, i1, b])
    i2 = min(i1 + 1, H)
    i2 == 0 && return (0.0, 0.0, 0.0)
    x1, y1, θ1 = xy[1, i2, b], xy[2, i2, b], heading[1, i2, b]
    return (1 - α) * x0 + α * x1, (1 - α) * y0 + α * y1, (1 - α) * θ0 + α * θ1
end

function _frame_limits(xs, ys)
    xmin, xmax = extrema(xs)
    ymin, ymax = extrema(ys)
    half = max(xmax - xmin, ymax - ymin) / 2 + 4
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    return (cx - half, cx + half, cy - half, cy + half)
end

"""
    animate_driving_inference(model, batch; path=..., fps=12, substeps=4) -> String

把真值和推理从同一初速滚出来，逐帧画自车。虚线是真值轨迹，实心车是推理。
旁车用 batch 里的间隙和横向偏移跟着时间往前开。返回 gif 路径。
"""
function animate_driving_inference(
    model,
    batch;
    path::AbstractString = joinpath(@__DIR__, "plots", "follow_lanechange.gif"),
    fps::Int = 12,
    substeps::Int = 4,
)
    fps > 0 || throw(ArgumentError("fps 必须为正，收到 $fps"))
    substeps > 0 || throw(ArgumentError("substeps 必须为正，收到 $substeps"))
    pred = infer_driving(model, batch)
    B = length(batch.kinds)
    H = size(pred["actions"], 2)
    kin = BicycleKinematics(; dt = model.dt, wheelbase = model.wheelbase)
    truth = rollout_actions(
        batch.gt_actions;
        kinematics = kin,
        state0 = vcat(
            zeros(Float32, 3, B),
            reshape(Float32.(vec(batch.velocity[1, end, :])), 1, B),
        ),
    )
    rolled = _matched_rollout(model, batch, pred["actions"])
    gap = vec(batch.agent_feats[1, 1, :]) .* 50
    lat = vec(batch.agent_feats[2, 1, :]) .* 10
    v_lead = vec(batch.agent_feats[3, 1, :]) .* 20
    nframes = H * substeps
    limits = map(1:B) do b
        τ_end = H * model.dt
        xs = vcat(truth.xy[1, :, b], rolled.xy[1, :, b], [0, gap[b], gap[b] + v_lead[b] * τ_end])
        ys = vcat(truth.xy[2, :, b], rolled.xy[2, :, b], [0, lat[b], lat[b]])
        return _frame_limits(xs, ys)
    end
    default(; titlefontsize = 11, guidefontsize = 10, legendfontsize = 8, framestyle = :box)
    anim = @animate for frame = 1:nframes
        s = frame / substeps
        τ = s * model.dt
        panels = map(1:B) do b
            title = _scene_title(batch.kinds, b)
            color = _SCENE_COLOR[b]
            x_lo, x_hi, y_lo, y_hi = limits[b]
            plt = plot(
                truth.xy[1, :, b],
                truth.xy[2, :, b];
                label = "truth",
                color = :gray,
                linestyle = :dash,
                linewidth = 2,
                aspect_ratio = :equal,
                xlims = (x_lo, x_hi),
                ylims = (y_lo, y_hi),
                xlabel = "x (m)",
                ylabel = "y (m)",
                title = title,
                legend = :best,
            )
            x, y, θ = _pose_at(rolled.xy, rolled.heading, b, s)
            if s >= 1
                last = min(ceil(Int, s), H)
                plot!(
                    plt,
                    rolled.xy[1, 1:last, b],
                    rolled.xy[2, 1:last, b];
                    label = "pred",
                    color = color,
                    linewidth = 2,
                )
            end
            plot!(plt, _car_shape(x, y, θ); label = "", color = color, alpha = 0.9)
            x_t, y_t, θ_t = _pose_at(truth.xy, truth.heading, b, s)
            plot!(plt, _car_shape(x_t, y_t, θ_t); label = "", color = :gray, alpha = 0.35)
            x_o = gap[b] + v_lead[b] * τ
            plot!(plt, _car_shape(x_o, lat[b], 0); label = "other", color = :black, alpha = 0.55)
            return plt
        end
        plot(panels...; layout = (2, 2), size = (1000, 800), plot_title = "follow and lane change")
    end
    mkpath(dirname(path))
    gif(anim, path; fps = fps)
    return path
end
