# Check recorded Julia actions by replaying them in fresh physics spaces.
# The Python run uses its own observations and regenerates actions independently.
using PushT
import JSON3

function check_trace(dir, row)
    r = JSON3.read(read(joinpath(dir, "$(row.seed).json"), String))
    @assert r.seed == row.seed && 1 <= r.steps <= 300
    @assert r.steps == length(r.poses)-1 == length(r.targets) == length(r.overlaps)
    Table(r.seed) do env
        @assert maximum(abs.(collect(state(env)) .- r.poses[1])) < 1e-8
        for (i,target) in enumerate(r.targets)
            s = step!(env, Float32.(target))
            @assert maximum(abs.(collect(s.pose) .- r.poses[i+1])) < 1e-7
            @assert abs(s.coverage-r.overlaps[i]) < 1e-8
            @assert !s.done || i == r.steps
        end
    end
    best = maximum(r.overlaps)
    @assert abs(best-row.best) < 1e-12
    @assert row.success == (best > 0.95)
    @assert row.score ≈ min(best / 0.95, 1.0)
    @assert row.steps == r.steps
    r.steps
end

function main()
    dir = isempty(ARGS) ? joinpath(@__DIR__, "..", "runs") : only(ARGS)
    summary = JSON3.read(read(joinpath(dir,"evaluation.json"), String))
    rows = summary.episodes
    n = length(rows)
    @assert length(unique(r.seed for r in rows)) == summary.count == n
    verified_steps = sum(r -> check_trace(dir, r), rows)
    @assert count(r -> r.success, rows) == summary.success
    @assert sum(r.score for r in rows) / n ≈ summary.mean_score
    result = (; verified_steps, n, julia_mean=summary.mean_score, julia_success=summary.success)
    path = joinpath(dir, "python.json")
    if isfile(path)
        python = JSON3.read(read(path, String))
        byseed = Dict(r.seed => r for r in python)
        @assert all(haskey(byseed,r.seed) for r in rows)
        refs = [byseed[r.seed] for r in rows]
        diff = [abs(a.score-b.score) for (a,b) in zip(rows, refs)]
        result = (; result..., python_mean=sum(r.score for r in refs) / n,
                  python_success=count(r -> r.success, refs),
                  mean_absolute_difference=sum(diff)/n,
                  max_absolute_difference=maximum(diff),
                  different_outcomes=[a.seed for (a,b) in zip(rows, refs) if a.success != b.success])
    end
    open(joinpath(dir, "comparison.json"), "w") do io
        JSON3.pretty(io, result)
        println(io)
    end
    println(result)
end
main()
