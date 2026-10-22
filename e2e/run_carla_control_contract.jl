#!/usr/bin/env julia
include("run_carla_recovery.jl")
function control_contract_main(args=ARGS)
    if "--help" in args
        println("python3 e2e/carla/control_experiment.py --client-path <wheel> --road-evidence <existing road evidence> --output <empty directory>");return
    end
    allowed=Set(["--action","--catalog","--client-path","--cases","--checkpoint","--output","--data","--target"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid control-contract options")
    option(k,d)=carla_option(args,k,d)
    action=option("--action","");action in ("diagnose","teacher","dagger","train") || error("unknown control-contract action")
    output=option("--output","");isempty(output) && error("output required");output=abspath(output)
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    checkpoint=option("--checkpoint","");isempty(checkpoint) && error("trusted frozen checkpoint required")
    saved=deserialize(checkpoint);get(saved,"backend","") in ("carla-road","carla-recovery") || error("unsupported checkpoint")
    model=saved["model"]
    if action=="train"
        target=Symbol(option("--target",""));data=load_control_dataset(split(option("--data",""),",");target)
        mkpath(output)
        result=open(joinpath(output,"batch-audit.csv"),"w") do io
            println(io,"epoch,indices_sha256,exposure_tensor_sha256")
            audit=(epoch,ids,x)->println(io,join((epoch,bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids))),JuliaFunE2E._image_hash(x)),","))
            fit_visual_policy!(model,data;epochs=16,lr=.0003,seed=46201,photometric_augmentation=true,
                color_augmentation=false,flip_augmentation=false,batch_audit=audit)
        end
        serialize(joinpath(output,"policy.jls"),Dict("format"=>1,"backend"=>"carla-road","model"=>model,"supervision_target"=>string(target)))
        open(joinpath(output,"training.toml"),"w") do io
            TOML.print(io,Dict("target"=>string(target),"epochs"=>16,"lr"=>.0003,"seed"=>46201,"unique_samples"=>data.unique_samples,
                "sampling"=>"full pass without replacement every epoch","losses"=>result.losses,
                "first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,"cnn_weight_change"=>result.cnn_weight_change);sorted=true)
        end
        return
    end
    cases=split(option("--cases",""),",");all(id->occursin(r"^[a-z_]+$",id),cases) || error("invalid cases")
    session=start_recovery(option("--catalog","");client_path=option("--client-path",nothing),port=25200,timeout=25,exclusive=true,
        expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
    try
        meta=collect_control_contract!(session,output;case_ids=cases,seedbase=action=="diagnose" ? 340000 : action=="teacher" ? 320000 : 321000,
            driver=action=="diagnose" ? :paired : action=="teacher" ? :teacher : :learner,model,
            maxsteps=action=="teacher" ? 300 : 100,diagnostic=action=="diagnose")
        open(joinpath(output,"summary.csv"),"w") do io
            println(io,"successes,completed,samples")
            println(io,join((count(r->r["terminal"]==1,meta["results"]),length(meta["results"]),meta["samples"]),","))
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && control_contract_main()
