#!/usr/bin/env julia
# Matched training arms. No diagnostics, validation or retained pixels are loaded.
include("run_carla_recovery.jl")
function train_transfer(args=ARGS)
    option(k,d)=carla_option(args,k,d)
    arm=option("--arm","");arm in ("control","color") || error("arm must be control or color")
    data=balanced_recovery_data([option("--data","")];max_samples=9000,unique_budget=9000)
    data.unique_samples==6460 || error("this frozen experiment requires the original 6460-frame training set")
    model=deserialize(option("--checkpoint",""))["model"]
    output=abspath(option("--output",""));isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    mkpath(output)
    result=open(joinpath(output,"batch-audit.csv"),"w") do io
        println(io,"epoch,indices_sha256,exposure_tensor_sha256")
        audit=(epoch,indices,x)->println(io,join((epoch,bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,indices))),JuliaFunE2E._image_hash(x)),","))
        fit_visual_policy!(model,data;epochs=12,lr=.0002,seed=41501,photometric_augmentation=true,
            color_augmentation=arm=="color",flip_augmentation=false,batch_audit=audit)
    end
    serialize(joinpath(output,"policy.jls"),Dict("format"=>1,"backend"=>"carla-road","model"=>model))
    open(joinpath(output,"training.toml"),"w") do io
        TOML.print(io,Dict("arm"=>arm,"epochs"=>12,"lr"=>.0002,"seed"=>41501,"unique_samples"=>data.unique_samples,
            "balanced_samples"=>data.balanced_samples,"losses"=>result.losses,"first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,
            "cnn_weight_change"=>result.cnn_weight_change,"color_augmentation"=>arm=="color","photometric_augmentation"=>true);sorted=true)
    end
    println("matched ",arm," fit finished");flush(stdout)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && train_transfer()
