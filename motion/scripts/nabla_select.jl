#!/usr/bin/env julia
module NablaSelect

using JSON3, MotionControl, SHA
include("nabla_average.jl")

const HELP = """
Usage: julia --project=motion motion/scripts/nabla_select.jl [--every N]
       [--weights policy|online|both] [--rank mean|worst]
       G1.xml RUN OUT VALIDATION.npz [VALIDATION.npz ...]

Re-evaluate trusted NablaMimic checkpoints on native Julia with the
training control rate. RUN contains report.json. Supply named validation
clips separate from training and final tests. By default consider all
saved deployment snapshots, including initialization when available and
the final policy. Paired EMA runs can also include online weights.
Rank by completed clips, then mean or worst normalized return.
Create a new OUT with policy.jls and selection.json. No training updates.
"""

digest(path) = bytes2hex(open(sha256,path))

function options(args)
    paths = String[]
    every = weights = rank = nothing
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag in ("--every","--weights","--rank")
            i += 1
            i <= length(args) && !startswith(args[i],"--") || error("missing value for $flag")
            value = args[i]
            if flag == "--every"
                isnothing(every) || error("duplicate --every")
                every = tryparse(Int,value)
                !isnothing(every) && every > 0 || error("--every must be positive")
            elseif flag == "--weights"
                isnothing(weights) || error("duplicate --weights")
                value in ("policy","online","both") || error("--weights expects policy, online or both")
                weights = Symbol(value)
            else
                isnothing(rank) || error("duplicate --rank")
                value in ("mean","worst") || error("--rank expects mean or worst")
                rank = Symbol(value)
            end
        elseif startswith(flag,"--")
            error("unknown option $flag")
        else
            push!(paths,flag)
        end
        i += 1
    end
    length(paths) >= 4 || error(HELP)
    xml,run,out = paths[1:3]
    clips = paths[4:end]
    (ispath(out) || islink(out)) && error("choose a fresh output directory")
    all(isfile,[xml;joinpath(run,"report.json");clips]) || error("missing XML, report or validation clip")
    allunique(digest.(clips)) || error("duplicate validation clips")
    return (; every,weights=something(weights,:policy),rank=something(rank,:mean),xml,run,out,clips)
end

interval(r,every) = something(every,haskey(r,:snapshots) ? r.snapshots.every : r.updates)

function plan(r,every,weights)
    n = r.updates
    r.name == "nablamimic" && n isa Int && n > 0 && n == length(r.history) ||
        error("expected a NablaMimic training run")
    weights in (:policy,:online,:both) || error("invalid weights")
    if weights !== :policy
        haskey(r,:online) && haskey(r,:nabla_update) && 0 < get(r.nabla_update,:policy_ema,0) < 1 ||
            error("online weights require a paired EMA run")
    end
    step = interval(r,every)
    step isa Int && step > 0 || error("invalid selection interval")
    if haskey(r,:snapshots)
        s = r.snapshots
        s.every isa Int && s.every > 0 && s.iterations == (s.every:s.every:n-1) ||
            error("invalid snapshot schedule")
    end
    if step < n
        haskey(r,:snapshots) && step % r.snapshots.every == 0 ||
            error("requested intermediate snapshot is unavailable")
    end
    schedule = NamedTuple[]
    if !isnothing(get(r,:selection,nothing))
        push!(schedule,(; iteration=0,weights=:initial))
    end
    for iteration in Iterators.flatten((step:step:n-1,(n,)))
        for kind in (weights === :both ? (:policy,:online) : (weights,))
            push!(schedule,(; iteration,weights=kind))
        end
    end
    return schedule
end

function checkpoint(run,n,candidate)
    i = candidate.iteration
    dir = i == 0 || i == n ? run : joinpath(run,"snapshots",string(i))
    return joinpath(dir,string(candidate.weights,".jls"))
end

function main(args)
    args == ["--help"] && return print(HELP)
    (; xml,run,out,clips,every,weights,rank) = options(args)
    report = read(joinpath(run,"report.json"))
    r = JSON3.read(report)
    schedule = plan(r,every,weights)
    paths = [checkpoint(run,r.updates,c) for c in schedule]
    all(isfile,paths) || error("missing requested checkpoint")
    fps = r.fps
    fps isa Int && fps > 0 || error("invalid control rate")
    training_engine = get(r,:engine,"mujoco")
    training_engine in ("mujoco","native") || error("unknown training engine")
    env = NablaEngine.Env(NablaEngine.load_g1(xml;dt=inv(Float32(fps))))
    library = SuperMimic.MotionLibrary([SuperMimic.load_motion(f,env) for f in clips])
    allunique(library.clips) || error("duplicate decoded validation clips")
    candidates = NamedTuple[]
    first_policy = nothing
    best = 0
    for (i,entry) in pairs(schedule)
        policy = NablaAverage.validate(Mimic.load_policy(paths[i]))
        Mimic._check_distill_policy(policy,env.task)
        if i == 1
            first_policy = policy
            (policy.head isa Mimic.G1Balance) == (get(r,:controller,nothing) == "g1_balance") ||
                error("checkpoint and training controller differ")
        else
            NablaAverage.check_layout(first_policy,policy)
        end
        score = Mimic.evaluate_library!(env,policy,library)
        push!(candidates,(; entry...,sha256=digest(paths[i]),score...))
        if best == 0 || Mimic._prefer_candidate(score,candidates[best]; rank)
            best = i
        end
    end

    winner = candidates[best]
    parent = dirname(abspath(out))
    mkpath(parent)
    # Publish both files together only after replaying the exact copied bytes.
    result = mktempdir(parent) do tmp
        dir = mkdir(joinpath(tmp,"result"))
        copy = cp(paths[best],joinpath(dir,"policy.jls"))
        digest(copy) == winner.sha256 || error("selected checkpoint changed during replay")
        check = Mimic.evaluate_library!(env,Mimic.load_policy(copy),library)
        check.evaluations == winner.evaluations || error("selected checkpoint replay changed")
        data = (; engine="native",training_engine,fps,updates=r.updates,
                xml_sha256=digest(xml),report_sha256=bytes2hex(sha256(report)),
                every=interval(r,every),weights,rank,
                clips=[(;name=basename(f),sha256=digest(f)) for f in clips],candidates,
                best_iteration=winner.iteration,best_weights=winner.weights,
                checkpoint_sha256=winner.sha256,reload_matches=true)
        open(joinpath(dir,"selection.json"),"w") do io
            JSON3.pretty(io,data)
        end
        mv(dir,out)
        data
    end
    println("Selected ",winner.weights," at update ",winner.iteration,
        " from ",length(candidates)," candidates, mean=",winner.mean_return,
        " worst=",winner.worst_return," completed=",winner.completed,"/",length(clips))
    return result
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
