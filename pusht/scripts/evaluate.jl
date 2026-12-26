using PushT, LinearAlgebra
import JSON3

function main()
    n = isempty(ARGS) ? 50 : parse(Int, ARGS[1])
    1 <= n <= 50 || error("Choose a test count between 1 and 50")
    dir = length(ARGS) < 2 ? joinpath(@__DIR__, "..", "runs") : ARGS[2]
    base = length(ARGS) < 3 ? 100000 : parse(Int, ARGS[3])
    mkpath(dir)
    BLAS.set_num_threads(1)
    model = load_policy()
    groups = collect(Iterators.partition(base:base+n-1, 10))
    stats = Vector{NamedTuple}(undef, n)
    Threads.@threads :dynamic for seeds in groups
        log_progress = function (step, active)
            println("seed $(first(seeds))   step $step   active $active")
            flush(stdout)
        end
        results = rollouts(model, seeds; on_chunk=log_progress)
        for r in results
            JSON3.write(joinpath(dir, "$(r.seed).json"), r)
            stats[r.seed-base+1] = (; r.seed, r.steps, r.score, r.success, r.best)
        end
    end
    summary = (; count=n, success=count(r -> r.success, stats), mean_score=sum(r.score for r in stats)/n,
               max_steps=300, steps_per_plan=8, diffusion_steps=100, episodes=stats)
    open(joinpath(dir,"evaluation.json"),"w") do io
        JSON3.pretty(io, summary)
        println(io)
    end
    println("success $(summary.success)/$n, mean score $(summary.mean_score)")
end

main()
