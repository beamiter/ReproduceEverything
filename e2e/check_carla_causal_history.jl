# Recorded raw sensor windows through the very same online causal ring buffer.
include("run_carla_causal_fit.jl")
function causal_check_main(args=ARGS)
    length(args)==4&&args[1]=="--root"&&args[3]=="--mode"||error("--root --mode data/replay")
    root=abspath(args[2]);mode=args[4];mode in ("data","replay")||error("invalid mode");out=joinpath(root,"pipeline-"*mode*".toml");ispath(out)&&error("one proof only")
    w=TOML.parsefile(joinpath(root,"windows.toml"));roles=[load_history_data(root,r) for r in ("train","development")]
    models=mode=="replay" ? [deserialize(joinpath(root,"fits",a,"diagnostic-policy.jls"))["model"] for a in ("repeated_current","real_past")] : CausalVisualPolicy[]
    before=fit_parameter_hash.(models);batch=mode=="replay" ? [[history_prediction(m,a==1 ? (;d...,images=repeat_current(d.images)) : d) for d in roles] for (a,m) in enumerate(models)] : []
    maxdiff=zeros(Float64,length(models));count=0
    for i in eachindex(w["roles"])
        role=w["roles"][i]=="train" ? 1 : 2;slot=w["slots"][i];d=roles[role];b=CausalRGBBuffer();token=w["episodes"][i];begin_episode!(b,token);last=-1;x=nothing
        for (id,t,p) in zip(w["frame_ids"][i],w["timestamps"][i],w["rgb_files"][i])
            id==last&&continue;bytes=read(p);length(bytes)==7680||error("native RGB size")
            rgb=permutedims(reshape(Float32.(bytes)./255f0,3,64,40),(2,3,1));x=push_history!(b,rgb,id,t;episode=token);last=id
        end
        x==d.images[:,:,:,slot]||error("offline stack differs from online history/padding")
        last==w["frame_ids"][i][3]&&maximum(b.frames)<=last||error("future frame in model input")
        for (a,m) in enumerate(models)
            input=a==1 ? repeat_current(reshape(x,64,40,9,1)) : reshape(x,64,40,9,1)
            pred=history_actions(m,input,d.speeds[slot:slot],d.commands[:,slot:slot]);delta=Float64(maximum(abs.(pred[:,1].-batch[a][role][:,slot])));maxdiff[a]=max(maxdiff[a],delta)
        end
        count+=1
    end
    count==552&&all(<=(2e-6),maxdiff)&&fit_parameter_hash.(models)==before||error("history replay failed")
    open(out,"w") do io;TOML.print(io,Dict("windows"=>count,"native_past_RGB_and_online_buffer_exact"=>true,"reset_padding_exact"=>true,"no_future_or_cross_episode"=>true,"model_parameters_unchanged"=>true,"single_sample_forwards"=>length(models)*count,"batch_forwards"=>length(models)*2,"maximum_prediction_differences"=>maxdiff,"new_simulation"=>0,"training"=>0));end
    println("causal pipeline ",mode," verified552 native windows;maxdelta=",maxdiff)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&causal_check_main()
