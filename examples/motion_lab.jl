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

function scene(name,plan,center,velocity,acceleration,radius,interval)
    duration = sum(sr.duration for sr in plan)
    bounds = [closest_approach(plan,center;velocity,acceleration,radius=r) for r in RADII]
    result = first(bounds)
    @assert all(b -> (b.distance,b.time,b.segment) == (result.distance,result.time,result.segment),bounds)
    @assert all(i -> !bounds[i].intersects || bounds[i+1].intersects,1:length(bounds)-1)
    @assert all(b -> b.intersects==(b.first_contact!==nothing),bounds)
    samples = map(PERIODS) do dt
        grid = collect(0.:dt:duration)
        last(grid)<duration && push!(grid,duration)
        rows = [sample_at(plan,center,velocity,acceleration,t) for t in grid]
        @assert minimum(last,rows)+1e-11>=result.lower_bound
        return rows
    end
    return (;name,duration,center,velocity,acceleration,
            radius=findfirst(==(radius),RADII)-1,interval=findfirst(==(interval),PERIODS)-1,
            commands=[axis_table(plan,i) for i in 1:2],
            segments=cumsum([s.duration for s in plan]),
            distance=result.distance,lower=result.lower_bound,time=result.time,
            contact=[b.first_contact for b in bounds],samples)
end

function examples()
    tangent = SyncResult([axis(-4.,2.,0.,0.,4.),axis(.75,0.,0.,0.,4.)],4.)
    scenes = [
        scene("移动交会",crossing(),[.7,2.675],[0.,-.7],[0.,0.],.75,1.),
        scene("恰好相切",[tangent],[0.,0.],[-1.,0.],[0.,0.],.75,.5),
        scene("错时通过",crossing(side=-1.),[0.,2.],[0.,-1.9],[0.,.25],.55,.5),
        scene("多段转向",route(),[.1,1.],[0.,-.2],[0.,0.],.5,1.),
    ]
    @assert scenes[1].distance < .75 < minimum(last,scenes[1].samples[2])
    @assert scenes[2].distance == .75 && scenes[2].time == 4/3
    @assert scenes[3].distance > .55
    @assert length(scenes[4].segments)==3
    return (;radii=RADII,periods=PERIODS,scenes)
end

# The data schema is limited to the generated numbers, strings and arrays.
function json(io,x)
    if x===nothing
        print(io,"null")
    elseif x isa Real
        isfinite(x) || error("nonfinite output")
        print(io,x)
    elseif x isa AbstractString
        print(io,'"',replace(x,'\\'=>"\\\\",'"'=>"\\\"",'<'=>"\\u003c",'\n'=>"\\n"),'"')
    elseif x isa NamedTuple
        print(io,'{')
        for (i,(k,v)) in enumerate(pairs(x))
            i>1 && print(io,',')
            json(io,String(k))
            print(io,':')
            json(io,v)
        end
        print(io,'}')
    elseif x isa AbstractVector
        print(io,'[')
        for (i,v) in enumerate(x)
            i>1 && print(io,',')
            json(io,v)
        end
        print(io,']')
    else
        error("unexpected data type")
    end
end

function export_lab(path,data=examples())
    ispath(path) && error("choose a new output path")
    template = read(joinpath(@__DIR__,"motion_lab.html"),String)
    placeholder = "__JULIAFUN_MOTION_DATA__"
    count(placeholder,template)==1 || error("missing or repeated data slot")
    html = replace(template,placeholder=>sprint(json,data))
    mktemp(dirname(abspath(path))) do tmp,io
        write(io,html)
        close(io)
        mv(tmp,path)
    end
    return path
end

function run(args=ARGS)
    length(args)==1 || error("usage: julia examples/motion_lab.jl output.html")
    output = abspath(only(args))
    ispath(output) && error("choose a new output path")
    println(export_lab(output))
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && MotionLab.run()
