using Holosoma, JSON3, LinearAlgebra, Serialization
using Random
BLAS.set_num_threads(1)
function train(name,dir,rounds,from)
    rounds > 0 || error("rounds must be positive")
    ispath(dir) && error("choose a new output directory")
    p = load_policy(name)
    # Julia Serialization is for your own local checkpoints only.
    tr = isnothing(from) || from == "--random" ? Trainer(p;random_start=from=="--random") : deserialize(from)
    tr isa Trainer && tr.policy.sha256 == p.sha256 || error("wrong checkpoint")
    n = tr.rounds
    initial_head = copy(tr.policy.layers[end].w)
    s = Simulator(tr.policy)
    try
        command = Holosoma.tracking(p) ? (t->(0.,0.,0.)) : (t->(.45,0.,0.))
        before = rollout(s;steps=250,command)
        rows = NamedTuple[]
        for _ in 1:rounds
            row = train_round!(tr,s)
            push!(rows,row)
            println(JSON3.write(row))
            flush(stdout)
        end
        after = rollout(s;steps=250,command)
        delta = norm(tr.policy.layers[end].w - initial_head)
        isfinite(delta) && delta > 0 || error("no actor change")
        mkpath(dir)
        actor_sha256 = export_onnx(tr.policy,joinpath(dir,"actor.onnx"))
        result = (;name,random_start=tr.random_start,from_round=n,rows,head_delta=delta,actor_sha256,before,after)
        serialize(joinpath(dir,"trainer.jls"),tr)
        write(joinpath(dir,"training.json"),JSON3.write(result)*"\n")
        return result
    finally
        close(s)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    2 <= length(ARGS) <= 4 || error("train.jl POLICY NEW_DIR [ROUNDS [--random|TRUSTED_LOCAL_CHECKPOINT]]")
    train(Symbol(ARGS[1]),ARGS[2],length(ARGS)>2 ? parse(Int,ARGS[3]) : 2,length(ARGS)>3 ? ARGS[4] : nothing)
end
