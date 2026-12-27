# Export a self-contained viewer from the actual Julia trajectory commands.
# No web service, plotting package, or browser-side optimization is needed.
module MotionLab
include(joinpath(@__DIR__,"..","traj","traj_final.jl"))
using .JuliaFunTraj

const RADII = collect(0:5:150)./100
const PERIODS = [2.,1.,.5,.25,.1,.05]

function axis(p,v,a,j,seconds)
    profile = Profile([seconds],[j])
    start = PVA(p,v,a)
    return TrajectoryResult(profile,integrate_profile(start,profile),0,1,true)
end

function crossing(;side=1.)
    x = axis(-4.,2.,0.,0.,4.)
    y = axis(-1.4side,0.,1.05side,-.525side,4.)
    return [SyncResult([x,y],4.)]
end

function route()
    start = [-4. 0. 0.; -.7 0. 0.]
    waypoints = zeros(2,5,3)
    waypoints[:,1,:] = [-1.5 1.5 4.; 1.2 -1. .7]
    limits = map(z->fill(z,2,3),(3.,-3.,2.,-2.,6.,-6.))
    plan,_,_ = topico(start,waypoints,limits...;sync_mode=SyncPhase,ts_rollout=0)
    @assert all(sr->isfinite(sr.duration),plan)
    return plan
end

# Each row describes one physical interval: absolute start time, then
# position, velocity, acceleration and jerk. Include the final state.
function axis_table(plan,i)
    commands = Vector{Float64}[]
    clock = 0.
    for segment in plan
        tr = segment.trajectories[i]
        t = 0.
        for (k,h) in enumerate(tr.profile.times)
            if h>0
                s = tr.knots[k]
                push!(commands,[clock+t,s.p,s.v,s.a,tr.profile.jerks[k]])
            end
            t += h
        end
        if t<segment.duration
            s = last(tr.knots)
            push!(commands,[clock+t,s.p,s.v,s.a,0.])
        end
        clock += segment.duration
    end
    tr = last(plan).trajectories[i]
    s = last(tr.knots)
    extra = max(0.,last(plan).duration-profile_duration(tr.profile))
    p,v,a = step_pva(s.p,s.v,s.a,0.,extra)
    push!(commands,[clock,p,v,a,0.])
    return commands
end

function sample_at(plan,center,velocity,acceleration,t)
    remaining = t
    index = 1
    while index<length(plan) && remaining>=plan[index].duration
        remaining -= plan[index].duration
        index += 1
    end
    function coordinate(tr)
        h = remaining-profile_duration(tr.profile)
        h<=0 && return first(at_time(first(tr.knots),tr.profile,remaining)).p
        s = last(tr.knots)
        return step_pva(s.p,s.v,s.a,0.,h)[1]
    end
    p = map(coordinate,plan[index].trajectories)
    c = center .+ t .* (velocity .+ t .* acceleration ./ 2)
    return [t,p[1],p[2],c[1],c[2],hypot(p[1]-c[1],p[2]-c[2])]
end

# Enclose the analytic bounds even when the nearest Float64 rounds inward.
function enclosure(result)
    lo,hi = Float64(result.lower),Float64(result.upper)
    return (;lower=lo>result.lower ? prevfloat(lo) : lo,
            upper=hi<result.upper ? nextfloat(hi) : hi,
            spans=[[Float64(a),Float64(b)] for (a,b) in result.outer])
end

function scene(name,plan,center,velocity,acceleration,radius,interval)
    duration = sum(sr.duration for sr in plan)
    bounds = [closest_approach(plan,center;velocity,acceleration,radius=r) for r in RADII]
    result = first(bounds)
    @assert all(b -> (b.distance,b.time,b.segment) == (result.distance,result.time,result.segment),bounds)
    @assert all(i -> !bounds[i].intersects || bounds[i+1].intersects,1:length(bounds)-1)
    @assert all(b -> b.intersects==(b.first_contact!==nothing),bounds)
    coverage = map(RADII) do r
        hits = contact_windows(plan,center;velocity,acceleration,radius=r)
        (;duration=enclosure(hits),phases=[enclosure(sampling_coverage(hits,dt)) for dt in PERIODS])
    end
    samples = map(PERIODS) do dt
        grid = collect(0.:dt:duration)
        last(grid)<duration && push!(grid,duration)
        rows = [sample_at(plan,center,velocity,acceleration,t) for t in grid]
        @assert minimum(last,rows)+1e-11>=result.lower_bound
        return rows
    end
    index = MotionMetricIndex(plan)
    windows = map(samples) do rows
        edges = first.(rows)
        metrics = motion_metrics(index, edges)
        [[edges[k], edges[k+1], m.duration, m.rms_velocity, m.rms_acceleration, m.rms_jerk]
         for (k,m) in enumerate(metrics)]
    end
    return (;name,duration,center,velocity,acceleration,windows,coverage,
            radius=findfirst(==(radius),RADII)-1,interval=findfirst(==(interval),PERIODS)-1,
            commands=[axis_table(plan,i) for i in 1:2],
            segments=cumsum([s.duration for s in plan]),
            distance=result.distance,lower=result.lower_bound,time=result.time,
            contact=[b.first_contact for b in bounds],samples)
end

function examples()
    tangent = SyncResult([axis(-4.,2.,0.,0.,4.),axis(.75,0.,0.,0.,4.)],4.)
    # Two crossings of a moving target, at 1 s and 3 s. Their sampling
    # phase intervals overlap even though their contact times are disjoint.
    double = SyncResult([axis(3.,-4.,2.,0.,4.),axis(-2.,1.,0.,0.,4.)],4.)
    scenes = [
        scene("移动交会",crossing(),[.7,2.675],[0.,-.7],[0.,0.],.75,1.),
        scene("恰好相切",[tangent],[0.,0.],[-1.,0.],[0.,0.],.75,.5),
        scene("错时通过",crossing(side=-1.),[0.,2.],[0.,-1.9],[0.,.25],.55,.5),
        scene("多段转向",route(),[.1,1.],[0.,-.2],[0.,0.],.5,1.),
        scene("两次交会",[double],[0.,-2.],[0.,1.],[0.,0.],.25,1.),
    ]
    @assert scenes[1].distance < .75 < minimum(last,scenes[1].samples[2])
    @assert scenes[2].distance == .75 && scenes[2].time == 4/3
    @assert scenes[3].distance > .55
    @assert length(scenes[4].segments)==3
    return (;radii=RADII,periods=PERIODS,scenes)
end

include("lab_export.jl")

export_lab(path,data=examples()) = export_html(path, joinpath(@__DIR__,"motion_lab.html"),
                                               "__JULIAFUN_MOTION_DATA__", data)

function run(args=ARGS)
    length(args)==1 || error("usage: julia examples/motion_lab.jl output.html")
    output = abspath(only(args))
    ispath(output) && error("choose a new output path")
    println(export_lab(output))
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && MotionLab.run()
