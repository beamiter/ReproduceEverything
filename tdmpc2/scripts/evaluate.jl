using TDMPC2, JSON3, LinearAlgebra
BLAS.set_num_threads(1)

function evaluate(args)
    mode = get(args,1,"prior")
    mode in ("prior","small","full") || error("Use prior, small or full")
    config = mode=="prior" ? nothing : mode=="small" ?
        PlanConfig(samples=32,elites=6,policy=4,iterations=2) : PlanConfig()
    keys = split(get(args,2,"mt30,mt80"),',')
    tasks = split(get(args,3,join(TASKS,',')),',')
    seeds,steps = parse(Int,get(args,4,"1")),parse(Int,get(args,5,"500"))
    seeds>=1 || error("Specify a positive seed count")
    out = mkpath(joinpath(@__DIR__,"..","runs","$(mode)_$steps"))
    for key in keys
        shared = key=="single" ? nothing : load_model(Symbol(key))
        for name in tasks
            t = ControlTask(name)
            m = isnothing(shared) ? load_model(Symbol(name)) : shared
            for seed in 1:seeds
                elapsed = @elapsed ep = rollout(m,t;seed,steps,config)
                path = joinpath(out,"$key-$name-$seed.json")
                write(path,JSON3.write(ep))
                println("$key  $mode  $name  seed=$seed  score=$(round(ep.score;digits=2))  $(round(elapsed;digits=3))s")
                flush(stdout)
            end
        end
    end
end
if ARGS==["--benchmark"]
    evaluate(["prior","mt30,mt80,single",join(TASKS,','),"5"])
    evaluate(["small","mt30,mt80","walker-walk,cartpole-swingup,pendulum-swingup,acrobot-swingup,cheetah-run,reacher-hard"])
    evaluate(["full","mt30","walker-walk"])
else
    evaluate(ARGS)
end
