"""Paired, single-episode evaluations with independent seeds per terrain and trial."""
module RPLAssess
using RPL, Random, LinearAlgebra, JSON3, SHA, Statistics

function episode(root,policy,kind,seed,difficulty,motions)
    env = RPL.TrainingEnv(root,kind;preset=:distill,rng=MersenneTwister(seed),difficulty,motions)
    try
        o = env.observation
        # A reset in one trial never changes the terrain or command of another.
        terrain_sha256 = bytes2hex(sha256(reinterpret(UInt8,vec(env.sim.terrain.heights))))
        clip_start = env.commands.start_time
        reference = env.commands.motion
        clip_sha256 = bytes2hex(sha256(reinterpret(UInt8,vec(reference.position))))
        initial = (;kind,seed,terrain_sha256,clip_sha256,clip_start,vx=o.cmd.vx,
                    yaw_rate=o.cmd.yaw_rate,stand=o.cmd.stand)
        workspace = policy isa RPL.Expert ? nothing : RPL.StudentWorkspace()
        dest = zeros(Float32,29)
        for step in 1:env.max_steps
            o = env.observation
            a = policy isa RPL.Expert ? RPL.expert_action(policy,o.teacher,o.critic_scan) :
                RPL.student_action!(dest,workspace,policy,o.state,o.depth,o.velocity)
            r = RPL.training_step!(env,a).reward
            r.done && return (;initial...,step,reason=r.reason)
        end
        error("missing episode boundary")
    finally
        close(env)
    end
end

function summarize(rows)
    falls = count(r -> r.reason in (:gravity,:low_height),rows)
    survived = length(rows)-falls
    return (;episodes=length(rows),falls,survived,mean_steps=mean(r.step for r in rows),
             steps=sum(r.step for r in rows),early_falls=count(r -> r.step<=50 &&
                    r.reason in (:gravity,:low_height),rows))
end

"""Compare models or revisions on identical initial terrain, clip, phase and command."""
function assess(root; model="teachers",trials=8,seed=1,difficulty=0.2)
    trials > 0 && seed >= 0 && 0 <= difficulty <= 1 || throw(ArgumentError("invalid evaluation settings"))
    files = RPL.checkpoint_paths(root)
    policies = if model=="teachers"
        RPL.load_teachers(root)
    else
        student = model in ("holosoma","original") ? RPL.load_student(getproperty(files,Symbol(model))) :
                  RPL.load_export(model;root)
        ntuple(_ -> student,4)
    end
    dir = joinpath(root,"rpl_training","data","motions","g1","falcon_accad_all")
    motions = filter(p->endswith(p,".npz"),readdir(dir;join=true))
    isempty(motions) && error("missing motion clips")
    rows = [episode(root,policies[i],kind,seed+4*(trial-1)+i-1,difficulty,motions)
            for trial in 1:trials for (i,kind) in pairs(RPL.TERRAINS)]
    by_terrain = [(;kind,summarize(filter(r -> r.kind==kind,rows))...) for kind in RPL.TERRAINS]
    return (;model,trials,seed,difficulty,julia=string(VERSION),total=summarize(rows),by_terrain,rows)
end

function compare(before,after)
    before.difficulty == after.difficulty || throw(ArgumentError("terrain difficulties differ"))
    length(before.rows)==length(after.rows)>0 || throw(ArgumentError("different or empty trial counts"))
    paired = [:kind,:seed,:terrain_sha256,:clip_sha256,:clip_start,:vx,:yaw_rate,:stand]
    for (a,b) in zip(before.rows,after.rows), k in paired
        getproperty(a,k)==getproperty(b,k) || throw(ArgumentError("unmatched trial $(a.seed), field $k"))
    end
    good(r) = string(r.reason) in ("motion_end","timeout")
    pairs = collect(zip(before.rows,after.rows))
    return (;matched=length(pairs),before=before.total,after=after.total,
            prevented=count(p -> !good(p[1]) && good(p[2]),pairs),
            regressed=count(p -> good(p[1]) && !good(p[2]),pairs))
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    if get(ARGS,1,"")=="--compare"
        length(ARGS)==3 || error("usage: assess.jl --compare BEFORE.json AFTER.json")
        JSON3.pretty(compare(JSON3.read(read(ARGS[2],String)),JSON3.read(read(ARGS[3],String))))
    else
        1 <= length(ARGS) <= 5 || error("usage: assess.jl RPL_ROOT [MODEL [TRIALS [SEED [DIFFICULTY]]]]")
        BLAS.set_num_threads(1)
        JSON3.pretty(assess(ARGS[1];model=get(ARGS,2,"teachers"),trials=parse(Int,get(ARGS,3,"8")),
                           seed=parse(Int,get(ARGS,4,"1")),difficulty=parse(Float64,get(ARGS,5,"0.2"))))
    end
    println()
end
end
