"""Compare analytic and numerical rear-axle motion under a planned speed profile."""
module DriveLab

using JuliaFun: bicycle_step, bicycle_rollout, bicycle_velocity
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj: PVA, JerkBasis, jerk_plan, motion_metrics, step_pva
include(joinpath(@__DIR__, "..", "diffusion", "diffusion_final.jl"))
using .JuliaFunDiffusion: adaptive_integrate_field
include("lab_export.jl")

const HZ = 40
const PERIODS = [1., 0.5, 0.25, 0.1, 0.05]
const L = 2.7
const START = (0., 0., 0.)
const PHASES = 8

# One second per phase. The speed is quadratic; steering stays fixed.
function route()
    plan = jerk_plan(JerkBasis(PHASES, Float64(PHASES)), [PVA(0,2,0)], [PVA(40,2,0)])
    return only(plan.trajectories)
end

function longitudinal(tr, phase, h)
    s = tr.knots[phase]
    return step_pva(s.p, s.v, s.a, tr.profile.jerks[phase], h)
end

# Use a single Euler slope throughout a step, including at display times
# between nodes. Neither the 40 Hz display nor a scrub changes the solution.
function euler(tr, angles, period)
    stride = round(Int, HZ*period)
    @assert HZ % stride == 0
    state = START
    path = [collect(state)]
    for (i, δ) in enumerate(angles), k in 0:stride:HZ-1
        _, v, _ = longitudinal(tr, i, k/HZ)
        slope = bicycle_velocity(state[3], δ, v; L)
        for j in 1:stride
            push!(path, collect(state .+ (j/HZ) .* slope))
        end
        state = Tuple(last(path))
    end
    return path
end

function scene(name, tr, angles)
    # Rear-axle velocity and yaw rate are linear in speed. At fixed
    # steering only the signed distance matters for the exact endpoint.
    controls = [(δ, tr.knots[i+1].p - tr.knots[i].p, 1.) for (i,δ) in enumerate(angles)]
    knots = bicycle_rollout(START, controls; L)
    path = [collect(START)]
    state = reshape(collect(START), 3, 1)
    max_position = max_heading = 0.
    calls = 0
    grid = (1:HZ) ./ HZ
    for (i, δ) in enumerate(angles)
        # Restart at every steering discontinuity, carrying forward the
        # numerical result so global drift remains observable.
        function field!(out, x, t)
            _, v, _ = longitudinal(tr, i, t[1])
            out[:,1] .= bicycle_velocity(x[3], δ, v; L)
        end
        solve = adaptive_integrate_field(field!, state; inplace=true, saveat=grid,
                                         atol=[1e-11,1e-11,1e-12], rtol=1e-11)
        state = solve.state
        calls += solve.evaluations
        for (j, h) in enumerate(grid)
            p, _, _ = longitudinal(tr, i, h)
            pose = bicycle_step(knots[i], δ, (p-tr.knots[i].p)/h, h; L)
            push!(path, collect(pose))
            dx, dy, dθ = pose .- view(solve.saved, :, 1, j)
            max_position = max(max_position, hypot(dx, dy))
            max_heading = max(max_heading, abs(dθ))
        end
    end
    @assert max_position < 1e-8 && max_heading < 1e-9
    estimates = [euler(tr, angles, dt) for dt in PERIODS]
    return (;name, angles, path, estimates, max_position, max_heading, calls)
end

function examples()
    tr = route()
    m = motion_metrics(tr)
    metrics = (;m.rms_velocity, m.rms_acceleration, m.rms_jerk)
    profile = [collect(longitudinal(tr, 1, 0.))]
    for i in 1:PHASES, j in 1:HZ
        push!(profile, collect(longitudinal(tr, i, j/HZ)))
    end
    turn = atan(L * π / (tr.knots[6].p-tr.knots[4].p))
    scenes = [
        scene("连续转弯", tr, deg2rad.([0,0,18,10,-10,-18,0,0])),
        scene("绕行变道", tr, deg2rad.([0,22,16,-23,-23,16,22,0])),
        scene("发卡弯", tr, [0.,0.,0.,turn,turn,0.,0.,0.]),
    ]
    return (;hz=HZ, wheelbase=L, periods=PERIODS, profile, metrics, scenes)
end

export_lab(path,data=examples()) = export_html(path, joinpath(@__DIR__,"drive_lab.html"),
                                               "__JULIAFUN_DRIVE_DATA__", data)

function run(args=ARGS)
    length(args)==1 || error("usage: julia --project=core examples/drive_lab.jl output.html")
    path = abspath(only(args))
    ispath(path) && error("choose a new output path")
    println(export_lab(path))
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && DriveLab.run()
