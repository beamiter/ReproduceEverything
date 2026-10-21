#!/usr/bin/env julia
include("run_carla_recovery.jl")
function road_main(args=ARGS)
    if "--help" in args
        println("python3 e2e/carla/road_experiment.py --client-path ../carla-client --baseline <trusted local policy.jls> --output <empty directory>");return
    end
    option(k,d)=carla_option(args,k,d)
    action=option("--action","evaluate")
    if action=="train-road"
        allowed=Set(["--action","--data","--checkpoint","--output","--epochs"])
        iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid road training options")
        data=balanced_recovery_data(split(option("--data",""),",");max_samples=9000,unique_budget=9000)
        saved=deserialize(option("--checkpoint",""));get(saved,"backend","") in ("carla-recovery","carla-road") || error("trusted CARLA checkpoint required")
        model=saved["model"];epochs=parse(Int,option("--epochs","24"));1<=epochs<=24 || error("road epoch budget")
        result=fit_visual_policy!(model,data;epochs,lr=.0005,flip_augmentation=false,photometric_augmentation=true)
        root=abspath(option("--output","e2e/artifacts/road"));mkpath(root)
        serialize(joinpath(root,"policy.jls"),Dict("format"=>1,"backend"=>"carla-road","model"=>model))
        open(joinpath(root,"training.toml"),"w") do io
            TOML.print(io,Dict("unique_samples"=>data.unique_samples,"balanced_samples"=>data.balanced_samples,"steer_bins"=>data.bins,
                "losses"=>result.losses,"first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,"cnn_weight_change"=>result.cnn_weight_change,
                "epochs"=>epochs,"lr"=>.0005,"photometric_augmentation"=>true,"flip_augmentation"=>false,
                "initialization"=>"frozen single-road model or previous road fit; same architecture");sorted=true)
        end
        return
    end
    recovery_main(args)
    root=abspath(option("--output","e2e/artifacts/road"))
    if action=="evaluate"
        results=TOML.parsefile(joinpath(root,"metrics.toml"))["results"]
        open(joinpath(root,"summary.csv"),"w") do io
            println(io,"successes,straight,left,right,collisions,completed")
            println(io,join((count(r->r["success"],results),
                (count(r->r["success"]&&startswith(r["case_id"],kind*"_"),results) for kind in ("straight","left","right"))...,
                count(r->r["collisions"]>0,results),length(results)),","))
        end
    elseif action in ("collect","dagger")
        meta=TOML.parsefile(joinpath(root,"dataset.toml"))
        open(joinpath(root,"summary.csv"),"w") do io
            println(io,"successes,completed,samples")
            println(io,join((count(r->r["terminal"]==1,meta["results"]),length(meta["results"]),meta["samples"]),","))
        end
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && road_main()
