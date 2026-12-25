"""Paired, single-episode evaluations with independent seeds per terrain and trial."""
module RPLAssess
using Random, LinearAlgebra, JSON3, SHA, Statistics

# Inspecting saved reports only needs JSON3 and the standard library.
const COMPARE_ONLY = abspath(PROGRAM_FILE)==(@__FILE__) && get(ARGS,1,"") in ("--compare","--compare-centers")
if !COMPARE_ONLY
    using RPL
end

# Measure the state seen by the policy. The simulator has already reset by
# the time training_step! returns a terminal transition.
mutable struct StoneTrace
    start_x::Float32
    last_x::Float32
    platform_samples::Int
    downward_samples::Int
    supported_outside::Bool
    available::Bool
    neighbor_samples::Vector{Int}
end
StoneTrace(start,last,platform,downward,outside,available) =
    StoneTrace(start,last,platform,downward,outside,available,zeros(Int,2))

# The centre tile ends at 4 m, followed by a 1 m flat strip. Keep a
# further 20 cm margin on either side to exclude straddling the boundary.
const NEIGHBOR = 5.2
function record_foot!(trace,i,vx,position,force_z)
    x,y,z = position
    if max(abs(x),abs(y)) <= 0.8
        trace.platform_samples += 1
        trace.downward_samples += force_z < -30
    end
    if z > -0.1 && force_z > 30
        along = sign(vx)*x
        trace.supported_outside |= along > 1.2
        trace.neighbor_samples[i] += along > NEIGHBOR
    end
end

function record!(trace::StoneTrace,sim,vx)
    trace.last_x = RPL.sim_state(sim)[1]
    loads = RPL.foot_forces(sim)
    if isnothing(loads)
        trace.available = false
        return
    end
    for (i,id) in pairs(sim.ids.feet)
        record_foot!(trace,i,vx,RPL.body_pose(sim,id).position,loads[3,i])
    end
end

function diagnostics(t::StoneTrace)
    return (;t.start_x,t.last_x,platform_samples=t.available ? t.platform_samples : nothing,
            downward_samples=t.available ? t.downward_samples : nothing,
            supported_outside=t.available ? t.supported_outside : nothing)
end

function episode(root,policy,kind,seed,difficulty,motions;crossing_vx=nothing)
    # Keep the ordinary evaluation usable with older revisions of RPL.
    options = isnothing(crossing_vx) ? (;) : (;crossing_vx)
    env = RPL.TrainingEnv(root,kind;preset=:distill,rng=MersenneTwister(seed),difficulty,motions,options...)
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
            !isnothing(crossing_vx) && !trace.available &&
                error("crossing assessment requires foot forces (Linux x86-64, MuJoCo 3.3.7)")
            o = env.observation
            a = policy isa RPL.Expert ? RPL.expert_action(policy,o.teacher,o.critic_scan) :
                RPL.student_action!(dest,workspace,policy,o.state,o.depth,o.velocity)
            transition = RPL.training_step!(env,a)
            r = transition.reward
            if r.done
                extra = isnothing(trace) ? (;) : diagnostics(trace)
                reason = r.reason
                if !isnothing(crossing_vx)
                    # FALCON gives timeout precedence over a simultaneous fall.
                    # Check the physical state on tick 500 independently for scoring.
                    x = transition.state
                    status = RPL.termination(env.sim.terrain,x,step;max_steps=env.max_steps+1)
                    status.terminated && (reason = status.reason)
                    extra = (;extra...,crossing=(;end_x=x[1],neighbor_samples=trace.neighbor_samples))
                end
                return (;initial...,step,reason,extra...)
            end
        end
        error("missing episode boundary")
    finally
        close(env)
    end
end

function fell(r)
    reason = string(r.reason)
    reason in ("gravity","low_height") && return true
    reason in ("timeout","motion_end") && return false
    throw(ArgumentError("unknown terminal reason $reason"))
end

function crossed(r)
    c = r.crossing
    return string(r.reason) == "timeout" && r.step == 500 &&
           sign(r.vx)*c.end_x > NEIGHBOR && all(>(0),c.neighbor_samples)
end

function summarize(rows)
    isempty(rows) && throw(ArgumentError("empty assessment"))
    falls = count(fell,rows)
    survived = length(rows)-falls
    crossing = hasproperty(first(rows),:crossing)
    for r in rows
        hasproperty(r,:crossing) == crossing || throw(ArgumentError("mixed assessment modes"))
        r.step isa Integer && 1 <= r.step <= 500 || throw(ArgumentError("invalid episode length"))
        if crossing
            string(r.kind) == "stepping_stones_columns" && 0 < abs(r.vx) <= 1 &&
                iszero(r.clip_start) && r.stand == 1 && iszero(r.yaw_rate) &&
                (fell(r) || (string(r.reason) == "timeout" && r.step == 500)) &&
                isfinite(r.crossing.end_x) && length(r.crossing.neighbor_samples) == 2 &&
                all(n -> n isa Integer && 0 <= n <= r.step,r.crossing.neighbor_samples) ||
                throw(ArgumentError("invalid crossing trial $(r.seed)"))
        end
    end
    extra = crossing ? (;crossed=count(crossed,rows)) : (;)
    return (;episodes=length(rows),falls,survived,mean_steps=mean(r.step for r in rows),
             steps=sum(r.step for r in rows),early_falls=count(r -> r.step<=50 && fell(r),rows),extra...)
end

"""Compare models or revisions on identical initial terrain, clip, phase and command."""
function assess(root; model="teachers",trials=8,seed=1,difficulty=0.2,terrain=:all,crossing_vx=nothing)
    kinds = terrain === :all ? RPL.TERRAINS : (terrain,)
    all(in(RPL.TERRAINS),kinds) || throw(ArgumentError("unknown terrain $terrain"))
    trials > 0 && seed >= 0 && 0 <= difficulty <= 1 || throw(ArgumentError("invalid evaluation settings"))
    if !isnothing(crossing_vx)
        terrain === :stepping_stones_columns && 0 < abs(Float32(crossing_vx)) <= 1 ||
            throw(ArgumentError("crossing requires stepping stones and 0 < |vx| <= 1"))
    end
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
    rows = [episode(root,policies[i],kind,seed+length(RPL.TERRAINS)*(trial-1)+i-1,difficulty,motions;crossing_vx)
            for trial in 1:trials for (i,kind) in pairs(RPL.TERRAINS) if kind in kinds]
    by_terrain = [(;kind,summarize(filter(r -> r.kind==kind,rows))...) for kind in kinds]
    return (;model,trials,seed,difficulty,julia=string(VERSION),total=summarize(rows),by_terrain,rows)
end

function compare(before,after;center_only=false)
    before.difficulty == after.difficulty || throw(ArgumentError("terrain difficulties differ"))
    length(before.rows)==length(after.rows)>0 || throw(ArgumentError("different or empty trial counts"))
    allunique((string(r.kind),r.seed) for r in before.rows) ||
        throw(ArgumentError("duplicate terrain and seed"))
    # Derive counts from the paired rows even when reading JSON (string reasons).
    totals = map((before,after)) do report
        total = summarize(report.rows)
        all(k -> hasproperty(report.total,k) && getproperty(report.total,k) == getproperty(total,k),keys(total)) ||
            throw(ArgumentError("inconsistent assessment totals"))
        total
    end
    crossing = hasproperty(totals[1],:crossed)
    crossing == hasproperty(totals[2],:crossed) || throw(ArgumentError("different assessment modes"))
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
        n > 0 && !all(r -> r.state_sha256 isa AbstractString && !isempty(r.state_sha256),rows) &&
            throw(ArgumentError("invalid initial state digest"))
        return n > 0
    end
    state_verified = has_states(before.rows) & has_states(after.rows)
    crossing && !state_verified && throw(ArgumentError("crossings require paired initial states"))
    state_verified && push!(paired,:state_sha256)
    for (a,b) in zip(before.rows,after.rows), k in paired
        left,right = getproperty(a,k),getproperty(b,k)
        # JSON numbers are decoded as Float64, whereas commands and clip
        # start phases are stored and serialized at Float32 precision.
        same = if k === :kind
            string(left) == string(right)
        elseif k in (:clip_start,:vx,:yaw_rate) && (left isa Float32 || right isa Float32)
            Float32(left) == Float32(right)
        else
            left == right
        end
        same || throw(ArgumentError("unmatched trial $(a.seed), field $k"))
    end
    pairs = collect(zip(before.rows,after.rows))
    extra = crossing ? (;gained_crossings=count(p -> !crossed(p[1]) && crossed(p[2]),pairs),
                        lost_crossings=count(p -> crossed(p[1]) && !crossed(p[2]),pairs)) : (;)
    return (;matched=length(pairs),state_verified,changed_maps,before=totals[1],after=totals[2],
            prevented=count(p -> fell(p[1]) && !fell(p[2]),pairs),
            regressed=count(p -> !fell(p[1]) && fell(p[2]),pairs),extra...)
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    if COMPARE_ONLY
        length(ARGS)==3 || error("usage: assess.jl --compare[-centers] BEFORE.json AFTER.json")
        JSON3.pretty(compare(JSON3.read(read(ARGS[2],String)),JSON3.read(read(ARGS[3],String));
                             center_only=ARGS[1]=="--compare-centers"))
    elseif get(ARGS,1,"") == "--crossing"
        3 <= length(ARGS) <= 7 || error("usage: assess.jl --crossing VX RPL_ROOT [MODEL [TRIALS [SEED [DIFFICULTY]]]]")
        BLAS.set_num_threads(1)
        JSON3.pretty(assess(ARGS[3];crossing_vx=parse(Float32,ARGS[2]),terrain=:stepping_stones_columns,
                           model=get(ARGS,4,"teachers"),trials=parse(Int,get(ARGS,5,"8")),
                           seed=parse(Int,get(ARGS,6,"1")),difficulty=parse(Float64,get(ARGS,7,"0.2"))))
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
