#!/usr/bin/env julia
# Actual stored RGB roundtrip and train/inference path agreement, without fitting.
include("run_carla.jl")

function audit_transfer(args=ARGS)
    option(k,d)=carla_option(args,k,d)
    data=load_route_dataset(option("--data",""));model=deserialize(option("--checkpoint",""))["model"]
    # Fixed evenly-spaced sample, not selected by error, includes all episodes.
    ids=unique(round.(Int,range(1,size(data.images,4);length=min(256,size(data.images,4)))))
    byte_equal=true;max_delta=0f0
    mktempdir() do dir
        for id in ids
            image=data.images[:,:,:,id];path=joinpath(dir,"frame.rgb")
            JuliaFunE2E._carla_write_rgb(path,image)
            decoded=Float32.(permutedims(reshape(read(path),3,64,40),(2,3,1)))./255f0
            byte_equal &= image==decoded
            control=route_policy_control(model,route_observation(image,data.speeds[id],argmax(data.commands[:,id])))
            raw=JuliaFunE2E.visual_actions(model,reshape(image,64,40,3,1),Float32[data.speeds[id]],data.commands[:,id:id])
            expected=(clamp(raw[1],-.7f0,.7f0),clamp(raw[2],0f0,.6f0),clamp(-raw[2],0f0,1f0))
            max_delta=max(max_delta,maximum(abs.(collect(control).-collect(expected))))
        end
    end
    result=Dict("samples"=>length(ids),"rgb_roundtrip_equal"=>byte_equal,"max_train_infer_control_delta"=>max_delta,
        "observation_fields"=>collect(string.(fieldnames(RouteObservation))),"source_samples"=>size(data.images,4),"fits"=>0)
    byte_equal && max_delta<=1f-6 || error("deterministic visual pipeline mismatch")
    open(option("--output","audit.toml"),"w") do io;TOML.print(io,result;sorted=true);end
    println(result)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && audit_transfer()
