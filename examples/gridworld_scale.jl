# julia --project=rl examples/gridworld_scale.jl --out DIR [--layout 8x9-gate] [--seeds 9616:9627]
module GridWorldScale

include("gridworld_stability.jl")
using LinearAlgebra: BLAS
const S = GridWorldStability
const G = S.G
const SIZES = ((4,4), (5,6), (8,9))
const LAYOUTS = ["$(h)x$(w)-$kind" => G.layout((h,w), (h,w),
                 kind == "gate" ? (h-1,w) : (cld(h,2),cld(w,2)))
                 for (h,w) in SIZES for kind in ("center","gate")]
const CHECKPOINTS = [600,900,1200,1800,2400]

function study(summary, policy, layouts, seeds)
    BLAS.set_num_threads(1)
    println(summary,"layout,seed,alpha,schedule,updates,shortest,successes,traps,cutoff,q_mae,q_max_error,trace_sha256,actions")
    println(policy,"layout,seed,alpha,schedule,updates,row,col,action,q_up,q_down,q_left,q_right,n_up,n_down,n_left,n_right")
    for (name, layout) in layouts
        dist, reference = G.oracle(layout)
        factor, remainder = divrem(length(layout.cells), length(G.CELLS))
        @assert iszero(remainder)
        # A single trajectory supplies both the equal-update and equal
        # draws-per-transition comparisons. Never count overlaps twice.
        checkpoints = sort(union(CHECKPOINTS, CHECKPOINTS .* factor))
        schedules = factor == 1 ? ("constant","step") : ("constant","step","scaled")
        # Only the first shard of the original layout replays the historical control.
        trials = name == "4x4-center" && 9616 in seeds ? [9602; collect(seeds)] : collect(seeds)
        println("Layout ",name," starts=",length(layout.cells)," seeds=",trials," checkpoints=",checkpoints)
        for seed in trials, alpha in (0.,.6), schedule in schedules
            drop = schedule == "scaled" ? 600*factor : 600
            S.trial!(summary,policy,seed,alpha,schedule,checkpoints,dist,reference;
                     layout,name,drop_after=drop)
            flush(summary)
            flush(policy)
        end
    end
end

function run(args=ARGS)
    usage = "gridworld_scale.jl --out DIR [--layout NAME] [--seeds FIRST:LAST]"
    iseven(length(args)) || error(usage)
    opts = Dict{String,String}()
    for i in 1:2:length(args)
        k = args[i]
        k in ("--out","--layout","--seeds") && !haskey(opts,k) || error(usage)
        opts[k] = args[i+1]
    end
    haskey(opts,"--out") || error(usage)
    bounds = parse.(Int, split(get(opts,"--seeds","9616:9627"),':'))
    length(bounds)==2 && 9616<=bounds[1]<=bounds[2]<=9627 || error(usage)
    layouts = filter(p -> !haskey(opts,"--layout") || first(p)==opts["--layout"], LAYOUTS)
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
abspath(PROGRAM_FILE)==(@__FILE__) && GridWorldScale.run()
