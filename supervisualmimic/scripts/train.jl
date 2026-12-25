# Usage: julia -O0 --project=. scripts/train.jl php5 3 runs/php5 2 32
using SuperVisualMimic, JSON3, Serialization, LinearAlgebra, Random
BLAS.set_num_threads(1)
function train(set, iterations, out, batch, horizon)
    iterations > 0 && batch >= 2 && iseven(batch) || error("positive iterations and even batch required")
    folder = Dict("php5"=>"php_g1_npz_split", "parkour16"=>"php_stage6_split")[set]
    dir = joinpath(SuperVisualMimic.asset_root(),folder,"train")
    isdir(dir) || error("run scripts/download.jl $set first")
    paths = filter(x -> endswith(x,".npz"),readdir(dir;join=true))
    cfg = get(ENV,"SVM_WIDTH","compact") == "full" ?
        TrainingConfig(; horizon,actor_hidden=(2048,1024,512,256),feature_dim=128,
                       dynamics_hidden=(2048,2048,2048),critic_hidden=(256,128),wm_updates=10) :
        TrainingConfig(; horizon)
    mkpath(out)
    s = Simulator()
    try
        t = Trainer(s; config=cfg, seed=1)
        lengths = [load_clip(path,s.meta;variant=0).frames for path in paths]
        all(>(cfg.wm_steps),lengths) || error("shorter clip than model window")
        sampler = ReturnSampler(lengths; gamma=cfg.gamma,max_step_reward=5f0*t.task.dt)
        open(joinpath(out,"metrics.jsonl"),"w") do log
            for iteration in 1:iterations
                samples = [sample_start(t.rng,sampler) for _ in 1:batch]
                clip_ids = first.(samples)
                starts = min.(last.(samples), lengths[clip_ids] .- cfg.wm_steps)
                variants = rand(t.rng,0:7,batch)
                clips = [load_clip(paths[i],s.meta;variant=v) for (i,v) in zip(clip_ids,variants)]
                result = train_iteration!(t,s,clips; starts,sampler,clip_ids)
                metrics = (;iteration, set, batch, horizon, clips=[c.name for c in clips],
                           starts, variants, result...)
                println(JSON3.write(metrics))
                println(log,JSON3.write(metrics))
                flush(log)
                flush(stdout)
                serialize(joinpath(out,"vision.jls"),vision_policy(t))
            end
        end
    finally
        close(s)
    end
end
train(get(ARGS,1,"php5"),parse(Int,get(ARGS,2,"1")),get(ARGS,3,"runs/train"),
      parse(Int,get(ARGS,4,"2")),parse(Int,get(ARGS,5,"32")))
