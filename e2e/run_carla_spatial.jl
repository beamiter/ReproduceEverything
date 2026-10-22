#!/usr/bin/env julia
include("run_carla_recovery.jl")
function spatial_main(args=ARGS)
    if "--help" in args
        println("python3 e2e/carla/spatial_experiment.py --client-path <wheel> --road-evidence <root> --control-evidence <root> --output <empty directory>");return
    end
    allowed=Set(["--action","--arm","--data","--checkpoint","--output","--catalog","--client-path","--cases","--seeds","--modes"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid spatial options")
    option(k,d)=carla_option(args,k,d)
    action=option("--action","");action in ("train","evaluate") || error("invalid spatial action")
    output=option("--output","");isempty(output) && error("output required");output=abspath(output)
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    saved=deserialize(option("--checkpoint",""));get(saved,"backend","")=="carla-road" || error("trusted road checkpoint required")
    model=saved["model"]
    if action=="train"
        get(saved,"supervision_target","")=="desired" || error("frozen desired initialization required")
        length(model.encoder.layers)==5 || error("ungated initialization required for both arms")
        arm=option("--arm","");arm in ("raw","gated") || error("invalid spatial training arm")
        initial_hash=bytes2hex(JuliaFunE2E.sha256(vcat((collect(reinterpret(UInt8,vec(p))) for p in Flux.trainables(model))...)))
        arm=="gated" && (model=spatial_gate_policy(model))
        actual_initial=bytes2hex(JuliaFunE2E.sha256(vcat((collect(reinterpret(UInt8,vec(p))) for p in Flux.trainables(model))...)))
        actual_initial==initial_hash || error("gate changed initialization")
        nparams=sum(length,Flux.trainables(model));nparams==36626 || error("parameter budget changed")
        data=load_curve_data(split(option("--data",""),","));mkpath(output)
        before=arm=="gated" ? copy(model.encoder[2].mask) : nothing
        result=open(joinpath(output,"batch-audit.csv"),"w") do io
            println(io,"epoch,indices_sha256,exposure_tensor_sha256")
            audit=(epoch,ids,x)->println(io,join((epoch,bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids))),JuliaFunE2E._image_hash(x)),","))
            fit_visual_policy!(model,data;epochs=16,lr=.0003,seed=47401,photometric_augmentation=true,
                color_augmentation=false,flip_augmentation=false,batch_audit=audit)
        end
        result.first_cnn_gradient_norm>0 && result.cnn_weight_change>0 || error("image encoder did not train")
        arm=="gated" && model.encoder[2].mask!=before && error("fixed feature gate changed")
        top_max=0.;lower_delta=0.
        if arm=="gated"
            features=model.encoder[1](data.images[:,:,:,1:16]);masked=model.encoder[2](features)
            top_max=maximum(abs,masked[:,1:6,:,:]);lower_delta=maximum(abs.(masked[:,7:end,:,:].-features[:,7:end,:,:]))
            top_max==0 && lower_delta==0 || error("native-data gate did not preserve declared feature regions")
        end
        serialize(joinpath(output,"policy.jls"),Dict("format"=>1,"backend"=>"carla-road","model"=>model,"supervision_target"=>"desired","spatial_arm"=>arm))
        open(joinpath(output,"training.toml"),"w") do io
            TOML.print(io,Dict("arm"=>arm,"samples"=>data.unique_samples,"source_samples"=>data.source_samples,"epochs"=>16,"lr"=>.0003,"seed"=>47401,
                "trainable_parameters"=>nparams,"initial_trainable_sha256"=>initial_hash,"selection_sha256"=>bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,data.selection_indices))),
                "losses"=>result.losses,"first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,"cnn_weight_change"=>result.cnn_weight_change,
                "gate_mask_sha256"=>arm=="gated" ? JuliaFunE2E._image_hash(model.encoder[2].mask) : "none","gate_nontrainable"=>true);sorted=true)
        end
        open(joinpath(output,"summary.csv"),"w") do io
            println(io,"arm,samples,parameters,initial_sha256,selection_sha256,gate_top_max,gate_lower_delta")
            println(io,join((arm,data.unique_samples,nparams,initial_hash,bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,data.selection_indices))),top_max,lower_delta),","))
        end
        println("spatial ",arm," training finished");flush(stdout);return
    end
    cases=split(option("--cases",""),",");seeds=parse.(Int,split(option("--seeds",""),","))
    length(cases)==length(seeds) && all(>=(0),seeds) || error("one seed per case required")
    modes=split(option("--modes","normal"),",")
    session=start_recovery(option("--catalog","");client_path=option("--client-path",nothing),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
    mkpath(output);results=Dict{String,Any}[]
    try
        for mode in modes,(id,seed) in zip(cases,seeds)
            dir=joinpath(output,"$mode-$id")
            try
                row=carla_toml(run_recovery!(session,model;case_id=id,seed,steps=300,mode=Symbol(mode),output=dir));row["execution_status"]="completed";push!(results,row)
            catch err
                push!(results,Dict("case_id"=>id,"mode"=>mode,"success"=>false,"terminal"=>"runtime_error","error"=>sprint(showerror,err)));rethrow()
            finally
                open(joinpath(output,"metrics.toml"),"w") do io
                    TOML.print(io,Dict("results"=>results,"requested"=>length(cases)*length(modes),"completed"=>length(results),"successes"=>count(x->x["success"],results));sorted=true)
                end
            end
            ffmpeg=Sys.which("ffmpeg")
            ffmpeg!==nothing && run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $(joinpath(dir,"frame%05d.ppm")) -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $(joinpath(dir,"camera.mp4"))`)
            println(mode," ",id,": ",results[end]);flush(stdout)
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && spatial_main()
