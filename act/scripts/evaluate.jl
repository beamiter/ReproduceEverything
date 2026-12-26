# julia --project=. -t2 scripts/evaluate.jl 100 runs 1000
using BimanualACT, LinearAlgebra
import JSON3

function evaluate(model, seeds, dir)
    p = load_policy(model)
    folder = mkpath(joinpath(dir, string(model)))
    rows = Vector{NamedTuple}(undef,length(seeds))
    parts = min(length(seeds), Threads.nthreads())
    Threads.@threads :static for worker in 1:parts
        World() do env
            for i in worker:parts:length(seeds)
                r = rollout(env,p,seeds[i])
                JSON3.write(joinpath(folder, "$(seeds[i]).json"),r)
                rows[i] = r.summary
                println(model, " ", r.summary)
                flush(stdout)
            end
        end
    end
    open(joinpath(dir,"$model.json"),"w") do io
        JSON3.pretty(io,rows)
        println(io)
    end
    println("$model  ",count(r->r.success,rows),"/",length(rows))
end

function main()
    BLAS.set_num_threads(1)
    n = length(ARGS) >= 1 ? parse(Int,ARGS[1]) : 100
    n > 0 || throw(ArgumentError("Provide a positive test count"))
    dir = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__,"..","runs")
    start = length(ARGS) >= 3 ? parse(Int,ARGS[3]) : 1000
    models = length(ARGS) >= 4 ? [Symbol(ARGS[4])] : [:lerobot, :original]
    if BimanualACT.library() == BimanualACT.OLD_LIB && length(ARGS) < 2
        dir = joinpath(dir,"legacy")
    end
    for model in models
        evaluate(model, start:start+n-1, dir)
    end
end
main()
