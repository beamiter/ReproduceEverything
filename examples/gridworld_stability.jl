# julia --project=rl examples/gridworld_stability.jl --out DIR [--smoke]
module GridWorldStability

include("gridworld_replay.jl")
using LinearAlgebra: BLAS
using Statistics: mean
const R = GridWorldReplay
const G = R.GridWorldStudy

function trial!(summary, policy, seed, alpha, schedule, checkpoints, dist, reference;
                layout=G.DEFAULT, name=nothing, drop_after=600)
    # The same initial model, replay state and Adam moments are retained until
    # the first lower-rate update. No checkpoint is selected by its score.
    change = schedule == "constant" ? nothing : (update=drop_after+1, eta=0.0005f0)
    draws = zeros(Int, size(reference))
    final_digest = Ref("")
    function record(k, model, slots, trace)
        # Dataset order is four consecutive actions per cell.
        for slot in slots
            draws[slot] += 1
        end
        k in checkpoints || return
        q = hcat([model(G.feature(s,layout)) for s in layout.cells]...)
        @assert all(isfinite, q) && sum(draws) == k*16
        label = "seed=$seed alpha=$alpha $schedule update=$k"
        result = G.assess(label, s -> vec(model(G.feature(s,layout))), dist, reference, layout)
        @assert result.max_error == maximum(abs, q .- reference)
        prefix = isnothing(name) ? (seed,alpha,schedule,k) : (name,seed,alpha,schedule,k)
        cutoff = length(layout.cells)-result.reached-result.traps
        final_digest[] = R.checkpoint_digest(trace,model)
        row = (prefix...,result.shortest,result.reached,result.traps,cutoff,
               mean(abs, q .- reference),result.max_error,final_digest[])
        if !isnothing(name)
            # One action digit for each nonterminal cell, in dataset order.
            row = (row..., join(argmax.(eachcol(q))))
        end
        println(summary, join(row,','))
        for (i, cell) in enumerate(layout.cells)
            values = Float64.(q[:,i])  # preserve each Float32 exactly in the CSV
            println(policy, join((prefix...,cell...,argmax(values),values...,draws[:,i]...),','))
        end
    end
    last = R.experiment(seed,alpha,maximum(checkpoints),dist,reference;
                        rate_change=change,on_update=record,layout)
    @assert final_digest[] == last.trace_sha256
end

function study(summary, policy; smoke=false)
    BLAS.set_num_threads(1)
    dist, reference = G.oracle()
    seeds = smoke ? (9601:9601) : (9601:9615)
    checkpoints = smoke ? (600,1200) : (600,900,1200,1800,2400)
    println("Julia=",VERSION," Flux=",pkgversion(R.Flux)," seeds=",seeds,
            " checkpoints=",checkpoints," Adam=0.005 step=0.0005 from update 601")
    println(summary,"seed,alpha,schedule,updates,shortest,successes,traps,cutoff,q_mae,q_max_error,trace_sha256")
    println(policy,"seed,alpha,schedule,updates,row,col,action,q_up,q_down,q_left,q_right,n_up,n_down,n_left,n_right")
    for seed in seeds, alpha in (0.,.6), schedule in ("constant","step")
        trial!(summary,policy,seed,alpha,schedule,checkpoints,dist,reference)
    end
end

function run(args=ARGS)
    smoke = "--smoke" in args
    options = filter(!=("--smoke"),args)
    length(args) == 2+smoke && length(options) == 2 && options[1] == "--out" ||
        error("usage: gridworld_stability.jl --out DIR [--smoke]")
    out = abspath(options[2])
    ispath(out) && error("choose a new output directory")
    mkpath(dirname(out))
    mktempdir(dirname(out)) do tmp
        open(joinpath(tmp,"summary.csv"),"w") do summary
            open(joinpath(tmp,"policy.csv"),"w") do policy
                study(summary,policy;smoke)
            end
        end
        mv(tmp,out)
    end
end
end
abspath(PROGRAM_FILE) == (@__FILE__) && GridWorldStability.run()
