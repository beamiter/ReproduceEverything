"""Paired, single-episode evaluations with independent seeds per terrain and trial."""
module RPLAssess
using RPL, Random, LinearAlgebra, JSON3, SHA, Statistics

# Measure the state seen by the policy. The simulator has already reset by
# the time training_step! returns a terminal transition.
mutable struct StoneTrace
    start_x::Float32
    last_x::Float32
    platform_samples::Int
    downward_samples::Int
    supported_outside::Bool
    available::Bool
end

function record!(trace::StoneTrace,sim,vx)
    trace.last_x = RPL.sim_state(sim)[1]
    loads = RPL.foot_forces(sim)
    if isnothing(loads)
        trace.available = false
        return
    end
    for (i,id) in pairs(sim.ids.feet)
        x,y,z = RPL.body_pose(sim,id).position
        # Leave 20 cm around the platform edge to exclude side contacts.
        if max(abs(x),abs(y)) <= 0.8
            trace.platform_samples += 1
            trace.downward_samples += loads[3,i] < -30
        end
        # Require a loaded foot beyond the platform in the commanded
        # direction. Reject contact down on the pit floor.
        trace.supported_outside |= sign(vx)*x > 1.2 && z > -0.1 && loads[3,i] > 30
    end
end

function diagnostics(t::StoneTrace)
    return (;t.start_x,t.last_x,platform_samples=t.available ? t.platform_samples : nothing,
            downward_samples=t.available ? t.downward_samples : nothing,
            supported_outside=t.available ? t.supported_outside : nothing)
end

function episode(root,policy,kind,seed,difficulty,motions)
    env = RPL.TrainingEnv(root,kind;preset=:distill,rng=MersenneTwister(seed),difficulty,motions)
    try
        o = env.observation
        # A reset in one trial never changes the terrain or command of another.
        terrain = env.sim.terrain.heights
        digest(z) = bytes2hex(sha256(reinterpret(UInt8,vec(z))))
        terrain_sha256 = digest(terrain)
        # Preserve a separate digest for comparisons to the original 8 m tile.
        pad = (size(terrain,1)-RPL._TILE)÷2
        center = pad == 0 ? (;) : (;center_sha256=digest(terrain[pad+1:end-pad,:]))
        clip_start = env.commands.start_time
        reference = env.commands.motion
        clip_sha256 = bytes2hex(sha256(reinterpret(UInt8,vec(reference.position))))
        x = RPL.sim_state(env.sim)
        state_sha256 = bytes2hex(sha256(reinterpret(UInt8,x)))
        trace = kind === :stepping_stones_columns ? StoneTrace(x[1],x[1],0,0,false,true) : nothing
        initial = (;kind,seed,terrain_sha256,center...,clip_sha256,clip_start,state_sha256,vx=o.cmd.vx,
                    yaw_rate=o.cmd.yaw_rate,stand=o.cmd.stand)
        workspace = policy isa RPL.Expert ? nothing : RPL.StudentWorkspace()
        dest = zeros(Float32,29)
        for step in 1:env.max_steps
            isnothing(trace) || record!(trace,env.sim,initial.vx)
            o = env.observation
            a = policy isa RPL.Expert ? RPL.expert_action(policy,o.teacher,o.critic_scan) :
                RPL.student_action!(dest,workspace,policy,o.state,o.depth,o.velocity)
            r = RPL.training_step!(env,a).reward
            if r.done
                extra = isnothing(trace) ? (;) : diagnostics(trace)
                return (;initial...,step,reason=r.reason,extra...)
            end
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
function assess(root; model="teachers",trials=8,seed=1,difficulty=0.2,terrain=:all)
    kinds = terrain === :all ? RPL.TERRAINS : (terrain,)
    all(in(RPL.TERRAINS),kinds) || throw(ArgumentError("unknown terrain $terrain"))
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
    # A filtered run keeps the route and seed of the corresponding full run.
    rows = [episode(root,policies[i],kind,seed+length(RPL.TERRAINS)*(trial-1)+i-1,difficulty,motions)
            for trial in 1:trials for (i,kind) in pairs(RPL.TERRAINS) if kind in kinds]
    by_terrain = [(;kind,summarize(filter(r -> r.kind==kind,rows))...) for kind in kinds]
    return (;model,trials,seed,difficulty,julia=string(VERSION),total=summarize(rows),by_terrain,rows)
end

function compare(before,after;center_only=false)
    before.difficulty == after.difficulty || throw(ArgumentError("terrain difficulties differ"))
    length(before.rows)==length(after.rows)>0 || throw(ArgumentError("different or empty trial counts"))
    paired = [:kind,:seed,:clip_sha256,:clip_start,:vx,:yaw_rate,:stand]
    tile(r) = center_only && hasproperty(r,:center_sha256) ? r.center_sha256 : r.terrain_sha256
    changed_maps = 0
    for (a,b) in zip(before.rows,after.rows)
        tile(a) == tile(b) || throw(ArgumentError("unmatched trial $(a.seed), terrain differs"))
        changed_maps += a.terrain_sha256 != b.terrain_sha256
    end
    # Reports predating the state digest can still be compared on their original fields.
    function has_states(rows)
        n = count(r -> hasproperty(r,:state_sha256),rows)
        n in (0,length(rows)) || throw(ArgumentError("incomplete initial state digests"))
        return n > 0
    end
    state_verified = has_states(before.rows) & has_states(after.rows)
    state_verified && push!(paired,:state_sha256)
    for (a,b) in zip(before.rows,after.rows), k in paired
        getproperty(a,k)==getproperty(b,k) || throw(ArgumentError("unmatched trial $(a.seed), field $k"))
    end
    good(r) = string(r.reason) in ("motion_end","timeout")
    pairs = collect(zip(before.rows,after.rows))
    return (;matched=length(pairs),state_verified,changed_maps,before=before.total,after=after.total,
            prevented=count(p -> !good(p[1]) && good(p[2]),pairs),
            regressed=count(p -> good(p[1]) && !good(p[2]),pairs))
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    if get(ARGS,1,"") in ("--compare","--compare-centers")
        length(ARGS)==3 || error("usage: assess.jl --compare[-centers] BEFORE.json AFTER.json")
        JSON3.pretty(compare(JSON3.read(read(ARGS[2],String)),JSON3.read(read(ARGS[3],String));
                             center_only=ARGS[1]=="--compare-centers"))
    else
        1 <= length(ARGS) <= 6 || error("usage: assess.jl RPL_ROOT [MODEL [TRIALS [SEED [DIFFICULTY [TERRAIN]]]]]")
        BLAS.set_num_threads(1)
        JSON3.pretty(assess(ARGS[1];model=get(ARGS,2,"teachers"),trials=parse(Int,get(ARGS,3,"8")),
                           seed=parse(Int,get(ARGS,4,"1")),difficulty=parse(Float64,get(ARGS,5,"0.2")),
                           terrain=Symbol(get(ARGS,6,"all"))))
    end
    println()
end
end
