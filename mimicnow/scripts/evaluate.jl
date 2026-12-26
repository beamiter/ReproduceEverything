using MimicNow, LinearAlgebra, JSON3, SHA, Statistics
BLAS.set_num_threads(1)

function main(out,model,paths)
    ispath(out) && error("choose a new output directory")
    names = [splitext(basename(normpath(p)))[1] for p in paths]
    allunique(names) || error("use distinct motion names")
    actor = load_actor(model)
    clearance = load_clearance(g1_root())
    sim = Simulator()
    rows = NamedTuple[]
    try
        mkpath(out)
        for (path,name) in zip(paths,names)
            frames = load_motion(path;clip=parse(Int,get(ENV,"MIMICNOW_CLIP","1")))
            run = evaluate(sim,actor,frames;clearance)
            save_replay(joinpath(out,name*".npz"),run)
            row = (;name,run.stats...)
            push!(rows,row)
            println(JSON3.write(row))
            flush(stdout)
        end
    finally
        close(sim)
    end
    result = (;seed=actor.seed,model_sha256=bytes2hex(sha256(read(model))),
              backend="MuJoCo CPU",physics_hz=200,control_hz=50,
              failed=count(r->r.failed,rows),norm_return=mean(r->r.norm_return,rows),
              body_rmse=mean(r->r.body_rmse,rows),clips=rows)
    open(joinpath(out,"evaluation.json"),"w") do io
        JSON3.pretty(io,result)
        println(io)
    end
end

length(ARGS) >= 3 || error("evaluate.jl NEW_DIR CHECKPOINT MOTION [MOTION ...]")
main(ARGS[1],ARGS[2],ARGS[3:end])
