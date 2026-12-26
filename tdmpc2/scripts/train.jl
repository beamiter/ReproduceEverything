# Usage: julia --project=. scripts/train.jl walker-walk 20 runs/my-run [prior|mppi] [resume]
using TDMPC2, JSON3, LinearAlgebra
BLAS.set_num_threads(1)

function evaluate(l,dir,label,seeds)
    scores = Float64[]
    for seed in seeds
        ep = rollout(l.model,l.task;seed)
        write(joinpath(dir,"$label-$seed.json"),JSON3.write(ep))
        push!(scores,ep.score)
    end
    sum(scores)/length(scores)
end

function main()
    t = ControlTask(get(ARGS,1,"walker-walk"))
    episodes = parse(Int,get(ARGS,2,"20"))
    dir = get(ARGS,3,joinpath(@__DIR__,"..","runs","scratch",t.name))
    mode = get(ARGS,4,"prior")
    mode in ("prior","mppi") || error("Expected prior or mppi")
    episodes>0 || error("Specify a positive total episode count")
    config = mode=="prior" ? nothing : PlanConfig(samples=16,elites=4,policy=2,iterations=2)
    ckpt = joinpath(dir,"training.jls")
    resume = get(ARGS,5,"")=="resume"
    # The fixed development seeds never enter replay. Test seeds are used only
    # after choosing the best snapshot by development return.
    dev = 401:403
    heldout = 1:5
    settings = (;task=t.name,mode,seed=1001,hidden=64,latent=32,lr=0.0008,
                capacity=100,steps=500,batch=32,horizon=3,warmup=2,updates=250,
                exploration=.25,config)
    mkpath(dir)
    spec = joinpath(dir,"config.json")
    log = joinpath(dir,"history.jsonl")
    if resume
        read(spec,String)==JSON3.write(settings) || error("Incompatible training settings")
        s = load_training(ckpt)
        episodes>=s.episodes || error("Requested fewer episodes than the saved checkpoint")
        s.learner.task.name==t.name || error("Incompatible checkpoint")
        entries = JSON3.read.(readlines(log))
        length(entries)==s.episodes+1 || error("History and saved episode differ")
        best = maximum(e.dev for e in entries)
    else
        isempty(readdir(dir)) || error("Use an empty output directory or specify resume")
        write(spec,JSON3.write(settings))
        s = Trainer(t;seed=settings.seed,capacity=settings.capacity,hidden=settings.hidden,
                    latent=settings.latent,lr=settings.lr)
        best = evaluate(s.learner,dir,"init-dev",dev)
        save_policy(joinpath(dir,"best.tdm"),s.learner)
        init = (;episode=0,dev=best,updates=0,decisions=0)
        write(log,JSON3.write(init)*"\n")
        println(init)
    end
    for i in s.episodes+1:episodes
        stats = train_episode!(s;settings.steps,settings.warmup,settings.updates,
                               settings.batch,settings.horizon,settings.exploration,config)
        score = evaluate(s.learner,dir,"latest-dev",dev)
        if score>best
            best = score
            save_policy(joinpath(dir,"best.tdm"),s.learner)
        end
        entry = (;stats...,dev=score)
        open(log,"a") do f
            println(f,JSON3.write(entry))
        end
        save_training(ckpt,s)
        println(entry)
        flush(stdout)
    end
    save_policy(joinpath(dir,"latest.tdm"),s.learner)
    selected = load_policy(joinpath(dir,"best.tdm"))
    init = Learner(t;seed=settings.seed,hidden=settings.hidden,latent=settings.latent)
    for (label,model) in (("initial",init.model),("selected",selected))
        sub = mkpath(joinpath(dir,label))
        scores = Float64[]
        for seed in heldout
            ep = rollout(model,t;seed)
            write(joinpath(sub,"$seed.json"),JSON3.write(ep))
            push!(scores,ep.score)
        end
        println(label,"  ",scores,"  mean=",sum(scores)/length(scores))
    end
end
main()
