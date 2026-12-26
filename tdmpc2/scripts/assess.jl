# Evaluate an exported .tdm with no trainer, demonstrations, or teacher model.
using TDMPC2, LinearAlgebra, JSON3
BLAS.set_num_threads(1)

function main(args)
    isempty(args) && error("Specify a .tdm file and optional output directory, mode, seeds")
    model = load_policy(args[1])
    task = ControlTask(String(model.name))
    output = mkpath(get(args,2,joinpath(@__DIR__,"..","runs","learned",task.name)))
    mode = get(args,3,"prior")
    config = if mode in ("prior","preview")
        nothing
    elseif mode=="mppi"
        PlanConfig(samples=16,elites=4,policy=2,iterations=2)
    else
        error("Expected prior, mppi, or preview (walker-walk only)")
    end
    seeds = parse.(Int,split(get(args,4,"1,2,3,4,5"),','))
    length(unique(seeds))==length(seeds) || error("Duplicate evaluation seed")
    scores = Float64[]
    for seed in seeds
        ep = mode=="preview" ? walk_mpc_rollout(;seed,model) : rollout(model,task;seed,config)
        write(joinpath(output,"$seed.json"),JSON3.write(ep))
        push!(scores,ep.score)
        println(task.name," seed=",seed," ",mode," ",round(ep.score;digits=2))
        flush(stdout)
    end
    println("mean=",sum(scores)/length(scores))
end
main(ARGS)
