# Run the exported 512-wide ACT with three independent visual queries per reset.
using BimanualACT, LinearAlgebra
import SHA
include("traces.jl")

function evaluate_full(dir; start=9000,n=12)
    n > 0 || throw(ArgumentError("Expected positive episode count"))
    file = joinpath(dir,"policy.zip")
    readout = json(joinpath(dir,"readout.json"))
    seeds = start:start+n-1
    if !isdisjoint(seeds,6000:5999+readout.demos) || !isdisjoint(seeds,7000:6999+readout.validation_demos)
        @warn "Evaluation includes training or calibration seeds"
    end
    bytes2hex(open(SHA.sha256,file)) == readout.policy_sha || error("Unexpected policy digest")
    policy = load_full_policy(file)
    episodes = NamedTuple[]
    mktempdir(dir) do tmp
        World() do env
            ZipArchives.ZipWriter(joinpath(tmp,"trajectories.zip")) do zip
                for seed in seeds
                    r = rollout(env,policy,seed;stop_on_success=false)
                    push!(episodes,r.summary)
                    ZipArchives.zip_newfile(zip,entry("full",seed);compress=true)
                    write(zip,trace(r))
                    println(r.summary)
                    flush(stdout)
                end
            end
        end
        open(joinpath(tmp,"evaluation.json"),"w") do io
            JSON3.pretty(io,episodes)
            println(io)
        end
        for file in ("evaluation.json","trajectories.zip")
            mv(joinpath(tmp,file),joinpath(dir,file);force=true)
        end
    end
    (;n,success=count(x->x.success,episodes),left_hold=count(x->x.left_hold,episodes))
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    start = length(ARGS)>1 ? parse(Int,ARGS[2]) : 9000
    n = length(ARGS)>2 ? parse(Int,ARGS[3]) : 12
    println(evaluate_full(ARGS[1];start,n))
end
