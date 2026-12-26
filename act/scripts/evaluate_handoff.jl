using BimanualACT, LinearAlgebra
import SHA
include("traces.jl")

function evaluate_handoff(dir; start=1000, n=100)
    n>0 || throw(ArgumentError("Expected a positive episode count"))
    path = joinpath(dir,"policy.zip")
    metadata = json(joinpath(dir,"training.json"))
    bytes2hex(open(SHA.sha256,path)) == metadata.policy_sha || error("Unexpected policy digest")
    policy = load_handoff(path)
    episodes = NamedTuple[]
    tmp = tempname(dir)
    World() do env
        ZipArchives.ZipWriter(tmp) do zip
            for seed in start:start+n-1
                r = rollout(env,policy,seed)
                push!(episodes,r.summary)
                ZipArchives.zip_newfile(zip,entry("scratch",seed);compress=true)
                write(zip,trace(r))
                if length(episodes)%10==0 || seed==start+n-1
                    println("n=",length(episodes)," success=",count(x->x.success,episodes),
                            " left_hold=",count(x->x.left_hold,episodes))
                    flush(stdout)
                end
            end
        end
    end
    mv(tmp,joinpath(dir,"trajectories.zip");force=true)
    open(joinpath(dir,"evaluation.json"),"w") do io
        JSON3.pretty(io,episodes)
        println(io)
    end
    episodes
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    dir = isempty(ARGS) ? joinpath(@__DIR__,"..","runs","handoff") : ARGS[1]
    start = length(ARGS)>1 ? parse(Int,ARGS[2]) : 1000
    n = length(ARGS)>2 ? parse(Int,ARGS[3]) : 100
    evaluate_handoff(dir;start,n)
end
