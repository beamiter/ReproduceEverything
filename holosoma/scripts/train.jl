using Holosoma, JSON3, LinearAlgebra, Serialization
using Random
BLAS.set_num_threads(1)

function terrain_args(args)
    if length(args)>=2 && args[end-1]=="--terrain"
        args[end] in ("flat","climb") || error("expected --terrain flat or climb")
        return args[1:end-2],Symbol(args[end])
    end
    args,:flat
end

# Retain compatibility with original flat-ground checkpoints. Replay belongs to
# its collision scene, so resuming a climb run requires the same terrain.
function restore_trainer(path,terrain)
    obj = deserialize(path)
    obj isa Trainer && terrain === :flat && return obj
    obj isa NamedTuple && obj.terrain === terrain && obj.trainer isa Trainer && return obj.trainer
    error("checkpoint terrain mismatch")
end

function train(name,dir,rounds,from;motion=nothing,terrain=:flat)
    rounds > 0 || error("rounds must be positive")
    ispath(dir) && error("choose a new output directory")
    p = load_policy(name;motion)
    # Julia Serialization is for your own local checkpoints only.
    tr = isnothing(from) || from == "--random" ? Trainer(p;random_start=from=="--random") : restore_trainer(from,terrain)
    tr isa Trainer && tr.policy.sha256 == p.sha256 || error("wrong checkpoint")
    tr.policy.clip == p.clip || error("checkpoint motion mismatch, supply the matching --motion NPZ")
    sweep = !isnothing(motion)
    test_steps = sweep ? size(p.clip,2) : 250
    n = tr.rounds
    initial_head = copy(tr.policy.layers[end].w)
    s = Simulator(tr.policy;terrain)
    try
        command = Holosoma.tracking(p) ? (t->(0.,0.,0.)) : (t->(.45,0.,0.))
        before = rollout(s;steps=test_steps,command)
        rows = NamedTuple[]
        for _ in 1:rounds
            steps = 128
            start_frame = sweep ? mod(tr.rounds*steps,size(p.clip,2)) : nothing
            row = train_round!(tr,s;steps,start_frame)
            push!(rows,row)
            println(JSON3.write(row))
            flush(stdout)
        end
        after = rollout(s;steps=test_steps,command)
        delta = norm(tr.policy.layers[end].w - initial_head)
        isfinite(delta) && delta > 0 || error("no actor change")
        mkpath(dir)
        actor_sha256 = export_onnx(tr.policy,joinpath(dir,"actor.onnx"))
        result = (;name,random_start=tr.random_start,from_round=n,rows,head_delta=delta,actor_sha256,before,after)
        if sweep
            result = (;result...,frames=size(p.clip,2),motion_sha256=motion_sha256(p))
        end
        if terrain !== :flat
            result = (;result...,terrain,spawn=s.spawn)
        end
        checkpoint = terrain === :flat ? tr : (;terrain,trainer=tr)
        serialize(joinpath(dir,"trainer.jls"),checkpoint)
        write(joinpath(dir,"training.json"),JSON3.write(result)*"\n")
        return result
    finally
        close(s)
    end
end
function main(args)
    args,terrain = terrain_args(args)
    motion = nothing
    if length(args)>=2 && args[end-1]=="--motion"
        motion = args[end]
        args = args[1:end-2]
    end
    2 <= length(args) <= 4 ||
        error("train.jl POLICY NEW_DIR [ROUNDS [--random|TRUSTED_LOCAL_CHECKPOINT]] [--motion MOTION.npz] [--terrain flat|climb]")
    train(Symbol(args[1]),args[2],length(args)>2 ? parse(Int,args[3]) : 2,
          length(args)>3 ? args[4] : nothing;motion,terrain)
end
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
