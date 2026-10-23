#!/usr/bin/env julia
include("run_carla_minimal_fit.jl")
function scale_output_metrics(pred,labels,ids=collect(axes(pred,2)))
    isempty(ids) && return Dict{String,Any}("samples"=>0)
    error=pred[:,ids].-labels[:,ids]
    Dict{String,Any}("samples"=>length(ids),"loss"=>Float64(mean(abs2,reshape(Float32[1,.2],2,1).*error)),
        "steer_mae"=>Float64(mean(abs,error[1,:])),"steer_max"=>Float64(maximum(abs,error[1,:])),"drive_mae"=>Float64(mean(abs,error[2,:])),"drive_max"=>Float64(maximum(abs,error[2,:])),
        "wrong_sign"=>count(i->abs(labels[1,i])>.02 && pred[1,i]*labels[1,i]<0,ids))
end
function scale_scores(model,data)
    pred=visual_actions(model,data.images,data.speeds,data.commands);all(isfinite,pred) || error("nonfinite prediction")
    parts=Dict{String,Any}()
    for side in ("left","right","straight")
        ids=findall(==(side),data.sides);parts[side]=scale_output_metrics(pred,data.labels,ids)
        for driver in ("teacher","learner")
            chosen=filter(i->data.drivers[i]==driver,ids);parts[side*"_"*driver]=scale_output_metrics(pred,data.labels,chosen)
        end
        for high in (true,false)
            chosen=filter(i->data.high_error[i]==high,ids);parts[side*(high ? "_high_error" : "_low_error")]=scale_output_metrics(pred,data.labels,chosen)
        end
    end
    Dict("overall"=>scale_output_metrics(pred,data.labels),"parts"=>parts,"strict_per_side_pass"=>all(fit_passed(parts[s]) for s in unique(data.sides))),pred
end
function scale_subset(data,rows;split=:train)
    ids=parse.(Int,[r["index"] for r in rows])
    result=(;images=data.images[:,:,:,ids],speeds=data.speeds[ids],labels=data.labels[:,ids],commands=data.commands[:,ids],split,
        sides=[r["side"] for r in rows],drivers=[r["driver"] for r in rows],high_error=[abs(parse(Float64,r["cte"]))>=.3 || abs(parse(Float64,r["heading"]))>=deg2rad(8) for r in rows],ids)
    for (i,r) in enumerate(rows)
        JuliaFunE2E._image_hash(result.images[:,:,:,i])==r["tensor_sha256"] || error("selected tensor changed")
        abs(result.speeds[i]-parse(Float32,r["speed"]))<1e-6 || error("selected speed changed")
        maximum(abs.(Float64.(result.labels[:,i]).-parse.(Float64,[r["desired_steer"],r["desired_drive"]])))<1e-6 || error("selected target changed")
    end
    result
end
function scale_input_hash(data,i)
    bytes=vcat(collect(reinterpret(UInt8,vec(data.images[:,:,:,i]))),collect(reinterpret(UInt8,Float32[data.speeds[i]/8f0])),collect(reinterpret(UInt8,vec(data.commands[:,i]))))
    bytes2hex(JuliaFunE2E.sha256(bytes))
end
function write_scale_predictions(file,rows,pred,labels)
    open(file,"w") do io
        println(io,"source_index,side,driver,episode,cte,heading,steer_target,drive_target,steer_pred,drive_pred")
        for (i,r) in enumerate(rows);println(io,join((r["index"],r["side"],r["driver"],r["episode"],r["cte"],r["heading"],labels[:,i]...,pred[:,i]...),","));end
    end
end
function scale_fit(initial,train,development,trainrows,devrows,folder;maxupdates=800,maxseconds=180,epoch_order=nothing,stop_on_train_success=true)
    train.split===:train && development.split===:validation || error("role boundary")
    mkpath(folder);model=deepcopy(initial);initial_params=copy(fit_parameter_vector(model));batchsize=min(64,size(train.images,4));batches=cld(size(train.images,4),batchsize)
    initial_train,initial_trainpred=scale_scores(model,train);initial_dev,initial_devpred=scale_scores(model,development)
    write_scale_predictions(joinpath(folder,"initial-train.csv"),trainrows,initial_trainpred,train.labels)
    write_scale_predictions(joinpath(folder,"initial-development.csv"),devrows,initial_devpred,development.labels)
    history=Dict{String,Any}[];exposure=zeros(Int,size(train.images,4));completed=0;callbacks=0;reason="update_budget";training_result=nothing;started=time();first_gradient=0.;previous=copy(initial_params)
    batchlog=open(joinpath(folder,"batches.csv"),"w");println(batchlog,"update,epoch,local_indices,source_indices,ordered_image_hash")
    function audit(step,indices)
        scores,_=scale_scores(model,train);x=train.images[:,:,:,indices];v=train.speeds[indices];y=train.labels[:,indices];c=train.commands[:,indices]
        loss,g=Flux.withgradient(m->JuliaFunE2E._visual_loss(m,x,v,y,c),model);gv=fit_parameter_vector(g[1]);all(isfinite,gv) && isfinite(loss) || error("nonfinite train gradient")
        cnn=Float64(norm(g[1].encoder.layers[1].weight));first_gradient==0 && (first_gradient=cnn)
        parameters=fit_parameter_vector(model);delta=norm(Float64.(parameters.-previous));previous=copy(parameters)
        row=Dict("update"=>step,"elapsed_seconds"=>time()-started,"images_exposed"=>sum(exposure),"cnn_gradient_norm"=>cnn,"total_gradient_norm"=>Float64(norm(gv)),"parameter_change_since_audit"=>delta,"parameter_sha256"=>fit_parameter_hash(model),"train"=>scores)
        push!(history,row)
        open(joinpath(folder,"progress.toml"),"w") do io;TOML.print(io,row;sorted=true);end
        println("N=",size(train.images,4)," audit update=",step," exposed=",sum(exposure)," train MAE left/right=",scores["parts"]["left"]["steer_mae"],"/",scores["parts"]["right"]["steer_mae"]);flush(stdout)
        scores
    end
    callback=(epoch,indices,x)->begin
        callbacks+=1;completed=callbacks-1
        if completed%20==0
            scores=audit(completed,indices)
            stop_on_train_success && scores["strict_per_side_pass"] && throw(MinimalFitStop("train_per_side_threshold"))
        end
        time()-started>=maxseconds && throw(MinimalFitStop("time_budget"))
        for index in indices;exposure[index]+=1;end
        println(batchlog,join((completed+1,epoch,join(indices,":"),join(train.ids[indices],":"),JuliaFunE2E._image_hash(x)),","))
    end
    try
        training_result=fit_visual_policy!(model,train;epochs=div(maxupdates,batches),batchsize,lr=.0003,seed=77002,batch_audit=callback,epoch_order=epoch_order)
        completed=maxupdates
    catch err
        err isa MinimalFitStop || rethrow();reason=err.reason
    finally
        close(batchlog)
    end
    isempty(history) || last(history)["update"]==completed || audit(completed,collect(1:min(batchsize,size(train.images,4))))
    final_train,trainpred=scale_scores(model,train);final_dev,devpred=scale_scores(model,development)
    write_scale_predictions(joinpath(folder,"final-train.csv"),trainrows,trainpred,train.labels)
    write_scale_predictions(joinpath(folder,"final-development.csv"),devrows,devpred,development.labels)
    open(joinpath(folder,"audit.toml"),"w") do io;TOML.print(io,Dict("history"=>history);sorted=true);end
    open(joinpath(folder,"exposure.csv"),"w") do io
        println(io,"source_index,side,driver,exposures")
        for (i,r) in enumerate(trainrows);println(io,join((r["index"],r["side"],r["driver"],exposure[i]),","));end
    end
    first_gradient>0 || error("CNN gradient path missing")
    completed==0 || norm(Float64.(fit_parameter_vector(model).-initial_params))>0 || error("no parameter update")
    file=joinpath(folder,"diagnostic-policy.jls");serialize(file,Dict("format"=>1,"backend"=>"carla-road","model"=>model,"diagnostic_only"=>true,"optimizer_saved"=>false))
    restored=deserialize(file)["model"];fit_parameter_hash(restored)==fit_parameter_hash(model) && visual_actions(restored,development.images,development.speeds,development.commands)==devpred || error("checkpoint roundtrip")
    result=Dict("samples"=>size(train.images,4),"sampled_epoch_losses"=>training_result===nothing ? Float32[] : training_result.losses,"batchsize"=>batchsize,"updates"=>completed,"stop"=>reason,"images_exposed"=>sum(exposure),"min_exposure"=>minimum(exposure),"max_exposure"=>maximum(exposure),"equivalent_epochs"=>sum(exposure)/length(exposure),
        "initial_parameter_sha256"=>bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,initial_params))),"first_cnn_gradient"=>first_gradient,"elapsed_seconds"=>time()-started,"initial_train"=>initial_train,"initial_development"=>initial_dev,"final_train"=>final_train,"final_development"=>final_dev,"checkpoint_roundtrip"=>true,"development_used_for_stopping"=>false)
    open(joinpath(folder,"result.toml"),"w") do io;TOML.print(io,result;sorted=true);end
    println("N=",result["samples"]," updates=",completed," stop=",reason," train strict=",final_train["strict_per_side_pass"]," development strict=",final_dev["strict_per_side_pass"]);flush(stdout);result
end
function scale_main(args=ARGS)
    if "--help" in args;println("Scale diagnostic --action init|train --output; train also --teacher-data --dagger-data --checkpoint --manifest-dir; no CARLA");return;end
    allowed=Set(["--action","--output","--teacher-data","--dagger-data","--checkpoint","--manifest-dir"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid scale options")
    option(k)=carla_option(args,k,"");action=option("--action");action in ("init","train") || error("action required")
    output=option("--output");isempty(output) && error("output required");isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    if action=="init"
        mkpath(output);Random.seed!(77001);model=VisualDrivingPolicy(navigation=true)
        serialize(joinpath(output,"initial-policy.jls"),Dict("format"=>1,"backend"=>"carla-road","model"=>model,"diagnostic_only"=>true,"seed"=>77001))
        open(joinpath(output,"initialization.toml"),"w") do io;TOML.print(io,Dict("seed"=>77001,"parameters"=>sum(length,Flux.trainables(model)),"parameter_sha256"=>fit_parameter_hash(model),"pretrained"=>false);sorted=true);end
        return
    end
    all(!isempty(option(k)) for k in ("--teacher-data","--dagger-data","--checkpoint","--manifest-dir")) || error("train options required")
    root=option("--manifest-dir");data=load_control_dataset([option("--teacher-data"),option("--dagger-data")];target=:desired)
    devrows=_minimal_csv(joinpath(root,"development.csv"));trainrows=_minimal_csv(joinpath(root,"train512.csv"));length(devrows)==96 && length(trainrows)==512 || error("frozen sample count changed")
    train=scale_subset(data,trainrows);dev=scale_subset(data,devrows;split=:validation)
    train_hashes=Set(scale_input_hash(train,i) for i in axes(train.images,4));dev_hashes=Set(scale_input_hash(dev,i) for i in axes(dev.images,4))
    train_rgb=Set(r["tensor_sha256"] for r in trainrows);dev_rgb=Set(r["tensor_sha256"] for r in devrows)
    intersect(Set(r["episode"] for r in trainrows),Set(r["episode"] for r in devrows))==Set() || error("episode overlap")
    isempty(intersect(train_hashes,dev_hashes)) && isempty(intersect(train_rgb,dev_rgb)) || error("input/RGB leakage")
    mkpath(output);open(joinpath(output,"isolation.toml"),"w") do io;TOML.print(io,Dict("train_actual_input_hashes"=>length(train_hashes),"development_actual_input_hashes"=>length(dev_hashes),"cross_input_overlap"=>0,"cross_rgb_overlap"=>0,"cross_episode_overlap"=>0);sorted=true);end
    initial=deserialize(option("--checkpoint"));get(initial,"seed",0)==77001 && initial["model"] isa VisualDrivingPolicy || error("fresh shared initialization required")
    results=Dict{String,Any}[];previous=Set{Int}()
    for n in (8,32,128,512)
        rows=_minimal_csv(joinpath(root,"train$n.csv"));length(rows)==n || error("level count changed");ids=Set(parse.(Int,[r["index"] for r in rows]));issubset(previous,ids) || error("not nested");previous=ids
        subset=scale_subset(data,rows);count(==("left"),subset.sides)==count(==("right"),subset.sides)==n÷2 || error("not side balanced")
        push!(results,scale_fit(initial["model"],subset,dev,rows,devrows,joinpath(output,"n$n")))
        open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed"=>length(results),"carla"=>0,"heldout"=>0);sorted=true);end
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && scale_main()
