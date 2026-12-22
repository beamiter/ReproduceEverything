# Train each map from scratch. Transfer the selection rule, not the parameters.
module GridWorldTransfer
include("gridworld_scale.jl")
using LinearAlgebra: BLAS
const Scale = GridWorldScale

function study(summary, policy, layouts, seeds)
    BLAS.set_num_threads(1)
    println(summary,"layout,seed,alpha,schedule,updates,shortest,successes,traps,cutoff,q_mae,q_max_error,trace_sha256,actions")
    println(policy,"layout,seed,alpha,schedule,updates,row,col,action,q_up,q_down,q_left,q_right,n_up,n_down,n_left,n_right")
    for (name, layout) in layouts
        dist, reference = Scale.G.oracle(layout)
        factor = div(length(layout.cells), length(Scale.G.CELLS))
        checkpoints = (600:100:2400) .* factor
        println("Layout ",name," seeds=",seeds," checkpoints=",checkpoints)
        # Only the first shard repeats the historical trajectories. These
        # controls are excluded from the comparison of selection rules.
        if name == "8x9-gate" && 9700 in seeds
            for seed in (9679,9692)
                Scale.S.trial!(summary,policy,seed,0.6,"step",checkpoints,dist,reference;layout,name)
            end
        end
        for seed in seeds, alpha in (0.,0.6), schedule in ("constant","step")
            Scale.S.trial!(summary,policy,seed,alpha,schedule,checkpoints,dist,reference;layout,name)
            flush(summary)
            flush(policy)
        end
    end
end

function run(args=ARGS)
    usage = "gridworld_transfer.jl --out DIR [--layout NAME] [--seeds FIRST:LAST]"
    iseven(length(args)) || error(usage)
    opts = Dict{String,String}()
    for i in 1:2:length(args)
        k = args[i]
        k in ("--out","--layout","--seeds") && !haskey(opts,k) || error(usage)
        opts[k] = args[i+1]
    end
    haskey(opts,"--out") || error(usage)
    bounds = parse.(Int, split(get(opts,"--seeds","9700:9711"),':'))
    length(bounds)==2 && 9700<=bounds[1]<=bounds[2]<=9711 || error(usage)
    layouts = filter(p -> !haskey(opts,"--layout") || first(p)==opts["--layout"], Scale.LAYOUTS)
    isempty(layouts) && error("unknown layout")
    out = abspath(opts["--out"])
    ispath(out) && error("choose a new output directory")
    mkpath(dirname(out))
    mktempdir(dirname(out)) do tmp
        open(joinpath(tmp,"summary.csv"),"w") do summary
            open(joinpath(tmp,"policy.csv"),"w") do policy
                study(summary,policy,layouts,bounds[1]:bounds[2])
            end
        end
        mv(tmp,out)
    end
end
end
abspath(PROGRAM_FILE)==(@__FILE__) && GridWorldTransfer.run()
