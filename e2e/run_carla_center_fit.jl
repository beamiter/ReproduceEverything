include("run_carla_scale.jl")
function center_data_paths(value)
    paths=value isa AbstractString ? [value] : value
    paths isa AbstractVector && !isempty(paths) && all(p->p isa AbstractString&&!isempty(p),paths)||error("explicit TRAIN dataset paths required")
    String.(paths)
end
function center_update!(model,opt,data,ids)
    x=data.images[:,:,:,ids];v=data.speeds[ids];y=data.labels[:,ids];c=data.commands[:,ids]
    loss,g=Flux.withgradient(m->JuliaFunE2E._visual_loss(m,x,v,y,c),model);all(isfinite,fit_parameter_vector(g[1]))&&isfinite(loss)||error("nonfinite true gradient")
    cnn=Float64(norm(g[1].encoder.layers[1].weight));Flux.update!(opt,model,g[1])
    (;loss=Float64(loss),cnn_gradient=cnn)
end
function center_fit_main(args=ARGS)
    length(args)==4 && args[1]=="--plan" && args[3]=="--output" || error("--plan --output required")
    plan=TOML.parsefile(args[2]);root=abspath(args[4]);isdir(root)&&!isempty(readdir(root))&&error("no repeated fit");mkpath(root)
    for (p,h) in zip(plan["input_paths"],plan["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(p)))==h||error("frozen training input changed");end
    manifests=[_minimal_csv(plan[k]) for k in ("control_manifest","fresh_manifest")]
    datasets=[scale_subset(load_control_dataset(center_data_paths(plan[k]);target=:desired),rows) for (k,rows) in zip(("old_data","fresh_data"),manifests)]
    all(d->size(d.images,4)==512&&d.split===:train,datasets)||error("512TRAIN only")
    initial=deserialize(plan["checkpoint"])["model"];before=fit_parameter_hash(initial);models=[deepcopy(initial),deepcopy(initial)];all(m->fit_parameter_hash(m)==before,models)||error("unmatched initialization")
    models[1].encoder[1].weight!==models[2].encoder[1].weight||error("shared model storage")
    opts=[Flux.setup(Flux.Adam(.0003f0),m) for m in models];rng=MersenneTwister(get(plan,"order_seed",1006001));exposure=zeros(Int,512);initial_metrics=[first(scale_scores(m,d)) for (m,d) in zip(models,datasets)];first_gradient=zeros(2);started=time();updates=0;reason="update_budget"
    open(joinpath(root,"updates.csv"),"w") do log
      println(log,"update,arm,loss,cnn_gradient_norm,slot_order_sha256,images_exposed")
      for epoch in 1:100
        order=randperm(rng,512)
        for at in 1:64:512
            if time()-started>=180;reason="shared_time_budget";break;end
            ids=order[at:at+63];slot_hash=bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids)))
            for (arm,(model,data,opt)) in enumerate(zip(models,datasets,opts))
                update=center_update!(model,opt,data,ids);updates==0&&(first_gradient[arm]=update.cnn_gradient)
                println(log,join((updates+1,arm,update.loss,update.cnn_gradient,slot_hash,64*(updates+1)),","))
            end
            exposure[ids].+=1;updates+=1;flush(log)
            if updates%100==0;println("paired_updates=",updates," exposure_per_arm=",sum(exposure));flush(stdout);end
        end
        reason=="shared_time_budget"&&break
      end
    end
    results=Dict{String,Any}[]
    for (arm,(model,data)) in enumerate(zip(models,datasets))
        folder=joinpath(root,arm==1 ? "control" : "fresh");mkpath(folder);metrics,pred=scale_scores(model,data);cnn_change=Float64(norm(model.encoder[1].weight.-initial.encoder[1].weight));first_gradient[arm]>0&&cnn_change>0||error("encoder did not train")
        file=joinpath(folder,"diagnostic-policy.jls");serialize(file,Dict("format"=>1,"backend"=>"carla-road","model"=>model,"diagnostic_only"=>true,"optimizer_saved"=>false))
        restored=deserialize(file)["model"];fit_parameter_hash(restored)==fit_parameter_hash(model)&&visual_actions(restored,data.images,data.speeds,data.commands)==pred||error("checkpoint roundtrip changed")
        write_scale_predictions(joinpath(folder,"train-predictions.csv"),manifests[arm],pred,data.labels)
        result=Dict("arm"=>arm==1 ? "control" : "fresh","updates"=>updates,"exposure"=>sum(exposure),"unique_images"=>512,"first_cnn_gradient_norm"=>first_gradient[arm],"cnn_weight_change"=>cnn_change,"initial_parameter_sha256"=>before,"final_parameter_sha256"=>fit_parameter_hash(model),"initial_train"=>initial_metrics[arm],"final_train"=>metrics,"checkpoint_roundtrip"=>true,"original_optimizer_restored"=>false)
        open(joinpath(folder,"result.toml"),"w") do io;TOML.print(io,result;sorted=true);end;push!(results,result)
    end
    fit_parameter_hash(initial)==before||error("protected initialization mutated")
    open(joinpath(root,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"paired_updates"=>updates,"exposure_per_arm"=>sum(exposure),"stop_reason"=>reason,"optimization_seconds"=>time()-started,"same_order_and_exposure"=>true,"training_images_per_arm"=>512,"development_used_in_optimization"=>false,"heldout"=>0));end
    println("paired fit complete updates=",updates,"; actual driving unassessed");flush(stdout)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&center_fit_main()
