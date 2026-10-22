#!/usr/bin/env julia
include("run_carla_recovery.jl")
function normalization_main(args=ARGS)
    if "--help" in args
        println("Fixed camera normalization comparison: --arm raw|normalized --data --checkpoint --output; 16 epochs only");return
    end
    allowed=Set(["--arm","--data","--checkpoint","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid normalization options")
    option(k,d)=carla_option(args,k,d)
    arm=option("--arm","");arm in ("raw","normalized") || error("unknown normalization arm")
    output=option("--output","");isempty(output) && error("output required")
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    saved=deserialize(option("--checkpoint",""));get(saved,"backend","")=="carla-road" || error("trusted road checkpoint required")
    model=saved["model"];model isa VisualDrivingPolicy && length(model.encoder.layers)==5 || error("raw CNN initialization required")
    data=load_curve_data(split(option("--data",""),","));mkpath(output)
    initial=bytes2hex(JuliaFunE2E.sha256(vcat((collect(reinterpret(UInt8,vec(p))) for p in Flux.trainables(model))...)))
    transform=arm=="normalized" ? normalize_camera_contrast : identity
    result=open(joinpath(output,"batch-audit.csv"),"w") do source
      open(joinpath(output,"network-audit.csv"),"w") do network
        for io in (source,network);println(io,"epoch,indices_sha256,tensor_sha256");end
        audit(io)=(epoch,ids,x)->println(io,join((epoch,bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids))),JuliaFunE2E._image_hash(x)),","))
        fit_visual_policy!(model,data;epochs=16,lr=.0003,seed=48601,photometric_augmentation=true,
            color_augmentation=false,flip_augmentation=false,batch_audit=audit(source),input_transform=transform,network_audit=audit(network))
      end
    end
    result.first_cnn_gradient_norm>0 && result.cnn_weight_change>0 || error("image encoder did not train")
    policy=arm=="normalized" ? ContrastNormalizedPolicy(model) : model
    serialize(joinpath(output,"policy.jls"),Dict("format"=>1,"backend"=>"carla-road","model"=>policy,"supervision_target"=>"desired","camera_transform"=>arm))
    open(joinpath(output,"training.toml"),"w") do io
        TOML.print(io,Dict("arm"=>arm,"samples"=>1306,"epochs"=>16,"lr"=>.0003,"seed"=>48601,"initial_trainable_sha256"=>initial,
            "trainable_parameters"=>sum(length,Flux.trainables(model)),"losses"=>result.losses,
            "first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,"cnn_weight_change"=>result.cnn_weight_change);sorted=true)
    end
    println(arm," fixed-budget fit completed");flush(stdout)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && normalization_main()
