# Re-run all six short updates, then verify restart on both optimizers.
include("train.jl")
function benchmark(dir)
    mkdir(dir)
    reports = NamedTuple[]
    for name in POLICIES
        dest = joinpath(dir,String(name))
        run = train(name,dest,3,nothing)
        p = deserialize(joinpath(dest,"trainer.jls")).policy
        probes = [randn(Xoshiro(i),Float32,length(p.center)) for i in 1:8]
        write(joinpath(dest,"probes.json"), JSON3.write([(obs=x,action=predict(p,x)) for x in probes]))
        resumed = name in (:g1_ppo,:g1_fastsac)
        if resumed
            warm,retry = dest*"-warm",dest*"-resumed"
            first = train(name,warm,1,nothing)
            last = train(name,retry,2,joinpath(warm,"trainer.jls"))
            @assert [first.rows;last.rows] == run.rows
            @assert last.after == run.after
            @assert read(joinpath(retry,"actor.onnx")) == read(joinpath(dest,"actor.onnx"))
        end
        push!(reports,(;run...,resume_checked=resumed))
        println("Verified ",name)
        flush(stdout)
    end
    random_runs = [train(name,joinpath(dir,"$(name)-random"),3,"--random")
                   for name in (:g1_ppo,:g1_fastsac)]
    write(joinpath(dir,"random.json"),JSON3.write(random_runs)*"\n")
    write(joinpath(dir,"benchmark.json"),JSON3.write(reports)*"\n")
end
length(ARGS) == 1 || error("benchmark_train.jl NEW_DIRECTORY")
benchmark(ARGS[1])
