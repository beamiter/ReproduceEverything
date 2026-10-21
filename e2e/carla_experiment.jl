#!/usr/bin/env julia
# Small real-CARLA collection -> full-CNN training -> held-out image ablations.
# Run inside the owned runtime.py server lifetime. No synthetic data fallback.
include("run_carla.jl")

function carla_experiment(args=ARGS)
    if "--help" in args
        println("julia --project=e2e e2e/carla_experiment.jl --client-path ../carla-client --port 25200 --output e2e/artifacts/carla-experiment")
        return
    end
    allowed=Set(["--client-path","--port","--output","--epochs","--train-spawns","--validation-spawns","--test-spawns"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid options; use --help")
    epochs=parse(Int,carla_option(args,"--epochs","24"))
    epochs>0 || error("epochs must be positive")
    client=carla_option(args,"--client-path",nothing)
    client===nothing && error("--client-path is required")
    root=abspath(carla_option(args,"--output",joinpath(@__DIR__,"artifacts","carla-experiment")))
    isdir(root) && !isempty(readdir(root)) && error("experiment output must be empty")
    sets=[parse.(Int,split(carla_option(args,key,default),",")) for (key,default) in
        (("--train-spawns","0,1,2,3,4,5,6,7"),("--validation-spawns","8,9"),("--test-spawns","10,11,12,13"))]
    flat=vcat(sets...)
    length(unique(flat))==length(flat) && all(>=(0),flat) || error("all spawn splits must be nonnegative and disjoint")
    common=["--client-path",client,"--port",carla_option(args,"--port","25200"),"--timeout","20","--exclusive","--map","Town01",
        "--lateral-jitter","0.35","--yaw-jitter","4"]
    mkpath(root)
    environment=joinpath(root,"environment");mkpath(environment)
    for name in ("Project.toml","Manifest.toml")
        source=joinpath(@__DIR__,name)
        isfile(source) && cp(source,joinpath(environment,name))
    end
    open(joinpath(root,"contract.toml"),"w") do io
        TOML.print(io,Dict("backend"=>"carla","map"=>"Town01","dt"=>0.05,"max_steps"=>600,
            "target_odometry_m"=>60,"train_spawns"=>sets[1],"validation_spawns"=>sets[2],"test_spawns"=>sets[3],
            "train_seed_base"=>19001,"validation_seed_base"=>24001,"test_seed_base"=>29000,
            "lateral_jitter_m"=>0.35,"yaw_jitter_deg"=>4,"policy_inputs"=>["RGB","speed"],
            "owned_launcher_signal_contract"=>"signals frozen green; no traffic compliance evaluation",
            "train_rounds"=>4,"train_steps_per_episode"=>120,"train_flip_augmentation"=>true,
            "criterion"=>"distance survival; not destination route completion");sorted=true)
    end
    for (splitname,spawns,seed) in (("train",sets[1],19001),("validation",sets[2],24001))
        rounds=splitname=="train" ? 4 : 1
        steps=splitname=="train" ? 120 : 400
        carla_main(vcat(common,["--mode","collect","--split",splitname,"--spawns",join(spawns,","),
            "--seed",string(seed),"--steps",string(steps),"--rounds",string(rounds),"--output",joinpath(root,splitname)]))
    end
    carla_main(["--mode","train","--data",joinpath(root,"train"),"--epochs",string(epochs),
        "--flip-augment","true","--output",joinpath(root,"model")])
    training=TOML.parsefile(joinpath(root,"model","training.toml"))
    training["first_cnn_gradient_norm"]>0 && training["cnn_weight_change"]>0 || error("actual CNN training was not established")
    saved=deserialize(joinpath(root,"model","policy.jls"))
    validation=load_carla_dataset(joinpath(root,"validation"))
    loss=JuliaFunE2E._visual_loss(saved["model"],validation.images,validation.speeds,validation.labels)
    open(joinpath(root,"validation.toml"),"w") do io
        TOML.print(io,Dict("samples"=>size(validation.images,4),"loss"=>Float64(loss),
            "used_for_gradients"=>false,"spawns"=>sets[2]);sorted=true)
    end
    # Check driving on the validation cases before consuming the held-out set.
    # A low teacher-forced loss alone is not evidence of closed-loop recovery.
    carla_main(vcat(common,["--mode","infer","--checkpoint",joinpath(root,"model","policy.jls"),
        "--spawns",join(sets[2],","),"--seed","24001","--steps","600","--image-modes","normal",
        "--output",joinpath(root,"validation-closed-loop")]))
    validation_closed_loop=TOML.parsefile(joinpath(root,"validation-closed-loop","metrics.toml"))["normal"]
    validation_closed_loop["successes"]>0 || error("no validation driving success; held-out tests were not run")
    carla_main(vcat(common,["--mode","infer","--checkpoint",joinpath(root,"model","policy.jls"),
        "--spawns",join(sets[3],","),"--seed","29000","--steps","600","--output",joinpath(root,"evaluation")]))
    # Same initialization as training, same test seeds and dynamics. Explicitly
    # untrained: never serialize it with a misleading CARLA-trained marker.
    Random.seed!(14821)
    baseline=VisualDrivingPolicy()
    session=start_carla(;client_path=client,port=parse(Int,carla_option(args,"--port","25200")),
        timeout=20,exclusive=true,expected_map="Town01",lateral_jitter=.35,yaw_jitter=4.)
    results=Dict{String,Any}[]
    function save_baseline(i)
        open(joinpath(root,"untrained-baseline.toml"),"w") do io
            TOML.print(io,Dict("policy"=>"untrained CNN initialization","results"=>results,
                "requested_cases"=>length(sets[3]),"recorded_cases"=>length(results),
                "successes"=>count(r->r["success"],results),"not_run_spawns"=>sets[3][(i+1):end]);sorted=true)
        end
    end
    try
        for (i,spawn) in enumerate(sets[3])
            try
                result=run_carla_episode!(session,baseline;spawn_index=spawn,seed=29000+i,
                    output=joinpath(root,"untrained-baseline","spawn$spawn"))
                record=carla_toml(result);record["execution_status"]="completed"
                push!(results,record)
            catch err
                push!(results,Dict("spawn_index"=>spawn,"seed"=>29000+i,"success"=>false,
                    "execution_status"=>"runtime_error","error"=>sprint(showerror,err)))
                save_baseline(i)
                rethrow()
            end
            save_baseline(i)
        end
    finally
        close_carla!(session)
    end
    println("Real CARLA experiment artifacts: ",root)
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && carla_experiment()
