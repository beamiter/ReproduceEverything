using MimicNow, LinearAlgebra, JSON3, SHA
BLAS.set_num_threads(1)

function run_store(out,checkpoint_path,directory,first_clip=1,last_clip=nothing)
    ispath(out) && error("choose a new output directory")
    store = MotionStore(directory)
    last_clip = something(last_clip,length(store))
    1 <= first_clip <= last_clip <= length(store) || error("invalid clip interval")
    actor = load_actor(checkpoint_path)
    clearance = load_clearance(g1_root())
    sim = Simulator()
    try
        mkpath(out)
        failed = steps = 0
        total = body = 0.
        open(joinpath(out,"clips.jsonl"),"w") do io
            for id in first_clip:last_clip
                clip = store[id]
                stats = evaluate(sim,actor,clip;clearance).stats
                println(io,JSON3.write((;id,name=store.names[id],stats...)))
                flush(io)
                failed += stats.failed
                steps += stats.steps
                total += stats.norm_return
                body += stats.body_rmse
            end
        end
        n = last_clip-first_clip+1
        report = (;first_clip,last_clip,clips=n,steps,failed,norm_return=total/n,body_rmse=body/n,
                  model_sha256=bytes2hex(sha256(read(checkpoint_path))),backend="MuJoCo CPU")
        write(joinpath(out,"summary.json"),JSON3.write(report)*"\n")
        println(JSON3.write(report))
    finally
        close(sim)
    end
end

3 <= length(ARGS) <= 5 || error("evaluate_store.jl NEW_DIR CHECKPOINT STORE [FIRST [LAST]]")
run_store(ARGS[1:3]...,parse.(Int,ARGS[4:end])...)
