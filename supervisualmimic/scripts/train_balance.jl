# julia -t 2 --project=. scripts/train_balance.jl runs/balance [generations refinement]
using SuperVisualMimic, JSON3, LinearAlgebra, SHA
function train_balance(out; generations=34, refinement=25, workers=min(Threads.nthreads(),4))
    workers>=1 || throw(ArgumentError("positive worker count required"))
    generations>=1 && refinement>=0 || throw(ArgumentError("invalid generation counts"))
    ispath(out) && (!isdir(out) || !isempty(readdir(out))) && error("choose an empty output directory")
    dir = joinpath(SuperVisualMimic.asset_root(),"php_g1_npz_split","train")
    isdir(dir) || error("run scripts/download.jl php5 first")
    path = first(filter(p->startswith(basename(p),"low_step__forward") && endswith(p,".npz"),
                       readdir(dir;join=true)))
    sims = Simulator[]
    try
        for _ in 1:workers
            push!(sims,Simulator())
        end
        clip = load_clip(path,first(sims).meta;variant=0)
        mkpath(out)
        meta = (;clip=clip.name,sha256=bytes2hex(open(sha256,path)),variant=0,standing_seed=1,
                gait_seed=47,refinement_seed=97,generations,refinement,workers,julia=string(VERSION))
        write(joinpath(out,"run.json"),JSON3.write(meta)*"\n")
        open(joinpath(out,"metrics.jsonl"),"w") do io
            function report(stats)
                row = JSON3.write(stats)
                println(io,row)
                flush(io)
                println(row)
                flush(stdout)
            end
            save(name,p) = SuperVisualMimic._atomic_serialize(joinpath(out,name*".jls"),p)
            standing = fit_standing(first(sims),clip;record=r->report((;stage=:stand,r...)))
            save("standing",standing)
            function record(stats,p)
                if stats.stage == :gait && stats.generation == generations
                    save("nominal",p)
                elseif stats.stage == :robust && stats.generation%5==0
                    save("robust-$(stats.generation)",p)
                end
                report(stats)
            end
            policy = fit_gait(sims,clip,standing;generations,refinement,record)
            save("gait",policy)
            save_gait(joinpath(out,"gait.json"),policy)
            policy
        end
    finally
        foreach(close,sims)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)<=3 || error("usage: train_balance.jl [output generations refinement]")
    BLAS.set_num_threads(1)
    train_balance(get(ARGS,1,"runs/balance");generations=parse(Int,get(ARGS,2,"34")),
                  refinement=parse(Int,get(ARGS,3,"25")))
end
