using TDMPC2, JSON3, LinearAlgebra
BLAS.set_num_threads(1)

function benchmark(dir,mode,seeds)
    t = ControlTask("walker-walk")
    model = load_model(Symbol(mode=="launch" ? "walker-run" : t.name))
    for seed in seeds
        ep = if mode=="launch"
            walk_rollout(;seed,model)
        elseif mode=="preview"
            walk_mpc_rollout(;seed,model)
        else
            rollout(model,t;seed)
        end
        out = mkpath(joinpath(dir,mode))
        write(joinpath(out,"$seed.json"),JSON3.write(ep))
        println(mode," ",seed,"  ",round(ep.score;digits=2),"  ",ep.config)
        flush(stdout)
    end
end

dir = get(ARGS,1,joinpath(@__DIR__,"..","runs","walking"))
modes = split(get(ARGS,2,"prior,preview"),',')
seeds = length(ARGS)>2 ? parse.(Int,split(ARGS[3],',')) : [1:5;501:515]
for mode in modes
    mode in ("prior","preview","launch") || error("Unknown controller $mode")
    benchmark(dir,mode,seeds)
end
