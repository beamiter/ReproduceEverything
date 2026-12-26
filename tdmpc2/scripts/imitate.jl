# Optional, demonstration-assisted fit of a compact policy and world model.
# Data are collected separately. No teacher is loaded in this script.
using TDMPC2, LinearAlgebra, JSON3, Random
BLAS.set_num_threads(1)

function dataset(dir,task)
    episodes = map(101:116) do seed
        ep = JSON3.read(read(joinpath(dir,"$seed.json")))
        ep.task==task.name && ep.mode=="walk_mpc" && ep.seed==seed && ep.steps==500 ||
            error("Expected a full walker demonstration, seed $seed")
        (;obs=Float32.(reduce(hcat,ep.observations)),
          actions=Float32.(reduce(hcat,ep.actions)),rewards=Float32.(ep.rewards))
    end
    x = reduce(hcat,[e.obs for e in episodes])
    μ = vec(sum(x;dims=2))./size(x,2)
    σ = sqrt.(vec(sum(abs2,x.-μ;dims=2))./size(x,2) .+ 0.01f0)
    replay = SequenceReplay(task;capacity=32)
    for e in episodes
        scaled = (e.obs.-μ)./σ
        record!(replay,scaled,e.actions,e.rewards)
        # Include the short get-up phase a second time.
        record!(replay,scaled[:,1:51],e.actions[:,1:50],e.rewards[1:50])
    end
    replay,μ,σ
end

function exportable(l,μ,σ)
    # Fold normalization into the first affine map for ordinary inference.
    raw = deepcopy(l)
    first = raw.model.encoder[1]
    first.weight ./= σ
    first.bias .-= first.weight' * μ
    raw
end

function fit(dir,dest,epochs)
    task = ControlTask("walker-walk")
    data,μ,σ = dataset(dir,task)
    s = Trainer(task;seed=243,hidden=64,latent=32,lr=0.001,bc=12)
    s.replay = data
    mkpath(dest)
    best = -Inf
    fixed = sample_batch(Xoshiro(146),data,128,3)
    open(joinpath(dest,"history.jsonl"),"w") do log
        for epoch in 0:epochs
            if epoch>0
                for i in 1:250
                    TDMPC2.replay_update!(s,32,3)
                end
            end
            loss = evaluate_loss(s.learner,fixed.obs,fixed.actions,fixed.rewards)
            raw = exportable(s.learner,μ,σ)
            scores = [rollout(raw.model,task;seed,record=false).score for seed in 401:403]
            dev = sum(scores)/length(scores)
            if dev>best
                best = dev
                save_policy(joinpath(dest,"best.tdm"),raw)
            end
            row = (;updates=s.learner.steps,dev,scores,loss)
            println(log,JSON3.write(row))
            flush(log)
            println(row)
            flush(stdout)
        end
    end
    m = load_policy(joinpath(dest,"best.tdm"))
    sub = mkpath(joinpath(dest,"selected"))
    for seed in [1:5;501:515]
        ep = rollout(m,task;seed)
        write(joinpath(sub,"$seed.json"),JSON3.write(ep))
        println("seed=",seed," score=",ep.score)
    end
end
fit(get(ARGS,1,"runs/dev/preview"),get(ARGS,2,"runs/distill"),parse(Int,get(ARGS,3,"12")))
