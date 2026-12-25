#!/usr/bin/env julia
module NablaDrift

using MotionControl, JSON3, SHA
const SM = SuperMimic
const NE = NablaEngine
const HELP = """
Usage: julia --project=motion motion/scripts/nabla_drift.jl [--fps 60]
       G1.xml OUT.json INITIAL.jls FINAL.jls CLIP.npz [CLIP.npz ...]

Use two trusted NablaMimic checkpoints from one run, its G1 XML and named
motions at the training rate. Older checkpoints omit the run ID, original
XML and joint names. Compatibility checks cannot establish provenance.

Measure the clipped neural output in radians before adding the controller,
using each checkpoint's own feature normalization. Drift is final minus
initial on the same reference inputs. Statistics weight all reference
steps equally, including steps beyond a fall. Closed-loop scores use
independent native rollouts and average over clips with equal weight.
"""

digest(path) = bytes2hex(open(sha256,path))

function options(args)
    files = String[]
    fps = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--fps"
            isnothing(fps) && i < length(args) || error("supply --fps once with a positive integer")
            i += 1
            fps = parse(Int,args[i])
            fps > 0 || error("--fps must be positive")
        else
            startswith(arg,"--") && error("unknown option $arg")
            push!(files,arg)
        end
        i += 1
    end
    length(files) >= 5 || error(HELP)
    xml,out,initial,final = files[1:4]
    clips = files[5:end]
    (ispath(out) || islink(out)) && error("choose a fresh output path")
    all(isfile,[xml,initial,final,clips...]) || error("missing XML, checkpoint or motion")
    allunique(digest.(clips)) || error("duplicate reference clips")
    return (; xml,out,initial,final,clips,fps=something(fps,60))
end

function parameter_shape(x::AbstractArray)
    all(isfinite,x) || error("nonfinite neural parameters")
    return size(x)
end
parameter_shape(x::Union{NamedTuple,Tuple}) = map(parameter_shape,x)

function check_pair(task,names,a,b)
    for p in (a,b)
        Mimic.XLA.canonical(p.method) == :nablamimic || error("expected NablaMimic checkpoints")
        Mimic._check_distill_policy(p,task)
        isfinite(p.base.action_clip) && p.base.action_clip > 0 || error("invalid neural action clip")
    end
    typeof(a.head) == typeof(b.head) || error("different reference controllers")
    if a.head isa Mimic.G1Balance
        for key in (:bias,:feedback,:feedforward)
            getproperty(a.head,key) == getproperty(b.head,key) || error("different controller $key")
        end
        # The controller's velocity lead depends on the control period.
        expected = Mimic.G1Balance(task,names)
        cols = task.joints+1:2task.joints
        a.head.feedforward[:,cols] == expected.feedforward[:,cols] ||
            error("controller velocity lead does not match the requested rate")
    end
    x,y = a.base,b.base
    (x.goal_frames,x.goal_stride,x.action_clip) == (y.goal_frames,y.goal_stride,y.action_clip) ||
        error("different goal windows or action clipping")
    typeof(x) == typeof(y) && parameter_shape(x.parameters) == parameter_shape(y.parameters) ||
        error("different neural architectures")
    same_stats = all((:sensor_moments,:goal_moments)) do key
        m,n = getproperty(x,key),getproperty(y,key)
        m.average == n.average && m.variance == n.variance
    end
    return (; balance=a.head isa Mimic.G1Balance, goal_frames=x.goal_frames,
        goal_stride=x.goal_stride, action_clip=x.action_clip,
        same_parameters=x.parameters == y.parameters, same_normalization=same_stats)
end

# One row per joint. Columns are the initial and final neural residuals and
# their paired difference. Accumulate in Float64 without retaining the clips'
# prediction matrices or giving more weight to a successful rollout.
function reference_stats(task,library,i,initial,final)
    data = library.clips[i]
    steps = size(data,2)-1
    energy = zeros(task.joints,3)
    peak = zeros(task.joints,3)
    for frames in Iterators.partition(1:steps,256)
        x = data[:,frames]
        refs = SM.motion_window(library.clips,fill(i,length(frames)),frames,
            initial.base.goal_frames,initial.base.goal_stride;advance=1)
        features, goals = SM.state_features(task,x), SM.actor_goal(task,x,refs)
        function residual(p)
            raw = SM.predict_action(p.base,features,goals)
            size(raw) == (task.joints,length(frames)) || error("incompatible policy output")
            all(isfinite,raw) || error("nonfinite neural residual")
            return Float64.(raw) .* task.action_scale
        end
        a, b = residual(initial), residual(final)
        for (k,values) in enumerate((a,b,b-a))
            for t in axes(values,2), j in axes(values,1)
                value = values[j,t]
                energy[j,k] += value^2
                peak[j,k] = max(peak[j,k],abs(value))
            end
        end
    end
    return (; steps,energy,peak)
end

function summarize(s,names; per_joint=false)
    function metrics(rows)
        function column(k)
            e = view(s.energy,rows,k)
            return (; rms_rad=sqrt(sum(e)/(s.steps*length(e))),
                     max_abs_rad=maximum(view(s.peak,rows,k)))
        end
        return (; initial=column(1), final=column(2), drift=column(3))
    end
    largest(values) = maximum(values) > 0 ? names[argmax(values)] : nothing
    summary = (; steps=s.steps, metrics(:)..., largest_rms_joint=largest(s.energy[:,3]),
               largest_peak_joint=largest(s.peak[:,3]))
    per_joint || return summary
    joints = [(; name, metrics(j:j)...) for (j,name) in pairs(names)]
    sort!(joints; by=j -> j.drift.rms_rad, rev=true)
    return (; summary...,joints)
end

function diagnose(env,initial,final,library,clips)
    task, names = env.task, env.joint_names
    policy = check_pair(task,names,initial,final)
    allunique(library.clips) || error("duplicate decoded reference clips")
    stats = [reference_stats(task,library,i,initial,final) for i in eachindex(library.clips)]
    pooled = (; steps=sum(s.steps for s in stats), energy=sum(s.energy for s in stats),
              peak=reduce((x,y) -> max.(x,y), (s.peak for s in stats)))
    a = Mimic.evaluate_library!(env,initial,library)
    b = Mimic.evaluate_library!(env,final,library)
    rows = map(eachindex(stats)) do i
        x,y = a.evaluations[i],b.evaluations[i]
        x.requested == y.requested == stats[i].steps || error("replay horizon mismatch")
        return (; name=basename(clips[i]), sha256=digest(clips[i]),
            reference=summarize(stats[i],names), steps_delta=y.steps-x.steps,
            return_delta=Float64(y.normalized_return)-x.normalized_return)
    end
    return (; policy, clips=rows, reference=summarize(pooled,names;per_joint=true),
            closed_loop=(; initial=a, final=b, mean_return_delta=b.mean_return-a.mean_return))
end

function main(args)
    args == ["--help"] && return print(HELP)
    (;xml,out,initial,final,clips,fps) = options(args)
    env = NE.Env(NE.load_g1(xml;dt=inv(Float32(fps))))
    library = SM.MotionLibrary([SM.load_motion(f,env) for f in clips])
    a, b = Mimic.load_policy(initial), Mimic.load_policy(final)
    results = diagnose(env,a,b,library,clips)
    report = (; engine="native", fps, substeps=env.task.decimation,
        xml_sha256=digest(xml), initial_sha256=digest(initial), final_sha256=digest(final), results...)
    parent = dirname(abspath(out))
    mkpath(parent)
    mktemp(parent) do tmp,io
        JSON3.pretty(io,report)
        println(io)
        close(io)
        mv(tmp,out)
    end
    println("Residual drift (rad): ",report.reference.drift,
            "  largest RMS: ",report.reference.largest_rms_joint,
            "  mean return delta: ",report.closed_loop.mean_return_delta)
    return report
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
