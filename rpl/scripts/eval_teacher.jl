"""Evaluate the released terrain teachers on four randomized RPL distillation environments."""
module RPLEvalTeacher

using RPL, JSON3, LinearAlgebra, Random, SHA

# Match training_runs/eval_teacher.py by counting only completed episodes.
# Also distinguish motion-end timeouts from surviving the whole time limit.
function summarize(lengths,reasons,partial)
    episodes = length(lengths)
    deadlines = count(==(:timeout),reasons)
    clips = count(==(:motion_end),reasons)
    gravity = count(==(:gravity),reasons)
    low_height = count(==(:low_height),reasons)
    deadlines + clips + gravity + low_height == episodes || error("unknown episode outcome")
    return (;episodes,finished_steps=sum(lengths),unfinished_steps=partial,
            mean_episode_length=episodes == 0 ? nothing : sum(lengths)/episodes,
            timeout_fraction=episodes == 0 ? nothing : (deadlines+clips)/episodes,
            time_limit=deadlines,motion_end=clips,gravity,low_height)
end

"""
    evaluate(root; steps=500, seed=1, difficulty=0.2)

Apply each teacher's mean action directly on its own terrain. The distillation
observations, commands and episode resets are the same as for student training.
Pass `difficulty=:auto` to use the motion-time curriculum instead of a fixed level.
"""
function evaluate(root; steps::Int=500, seed::Int=1, difficulty=0.2)
    steps > 0 || throw(ArgumentError("steps must be positive"))
    difficulty===:auto || 0 <= difficulty <= 1 || throw(ArgumentError("difficulty must be auto or in [0,1]"))
    rng = MersenneTwister(seed)
    teachers = RPL.load_teachers(root)
    paths = RPL.checkpoint_paths(root).teachers
    dir = joinpath(root,"rpl_training","data","motions","g1","falcon_accad_all")
    motions = filter(p -> endswith(p,".npz"),readdir(dir;join=true))
    isempty(motions) && error("no ACCAD motions")
    envs = RPL.TrainingEnv[]
    try
        for kind in RPL.TERRAINS
            push!(envs,RPL.TrainingEnv(root,kind;preset=:distill,rng,difficulty,motions,randomize=true))
        end
        routes = collect(0:length(envs)-1)
        lengths = [Int[] for _ in envs]
        reasons = [Symbol[] for _ in envs]
        current = zeros(Int,length(envs))
        for _ in 1:steps
            states = stack(e.observation.teacher for e in envs)
            scans = stack(e.observation.critic_scan for e in envs)
            actions = RPL.expert_action(teachers,states,scans,routes)
            for (i,env) in pairs(envs)
                status = RPL.training_step!(env,actions[:,i]).reward
                current[i] += 1
                if status.done
                    push!(lengths[i],current[i])
                    push!(reasons[i],status.reason)
                    current[i] = 0
                end
            end
        end
        by_terrain = map(eachindex(envs)) do i
            course = envs[i].course
            progress = isnothing(course) ? (;) : (;course.level,course.highest,course.promotions,course.demotions)
            (;terrain=RPL.TERRAINS[i],route=routes[i],teacher_sha256=bytes2hex(open(sha256,paths[i])),progress...,
              summarize(lengths[i],reasons[i],current[i])...)
        end
        total = summarize(reduce(vcat,lengths),reduce(vcat,reasons),sum(current))
        sim = first(envs).sim
        mujoco = unsafe_string(ccall(RPL._mj(sim,:mj_versionString),Cstring,()))
        return (;julia=string(VERSION),mujoco,preset=:distill,seed,steps,envs=length(envs),
                max_episode_length=first(envs).max_steps,randomize=true,motions=length(motions),
                fixed_difficulty=difficulty===:auto ? nothing : difficulty,total...,by_terrain)
    finally
        foreach(close,envs)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    1 <= length(ARGS) <= 4 || error("usage: eval_teacher.jl RPL_ROOT [STEPS [SEED [DIFFICULTY]]]")
    BLAS.set_num_threads(1)
    steps = parse(Int,get(ARGS,2,get(ENV,"EVAL_STEPS","500")))
    seed = parse(Int,get(ARGS,3,"1"))
    difficulty = get(ARGS,4,"")=="auto" ? :auto : parse(Float64,get(ARGS,4,"0.2"))
    JSON3.pretty(evaluate(ARGS[1];steps,seed,difficulty))
    println()
end

end
