#!/usr/bin/env julia
include("run_carla_scale.jl")
function sign_audit_main(args=ARGS)
    if "--help" in args;println("Read-only frozen106 steering/context/nearest audit; --manifest --stage --teacher-data --dagger-data --new-data --output; no fit or CARLA");return;end
    keys=Set(["--manifest","--stage","--teacher-data","--dagger-data","--new-data","--output"])
    iseven(length(args)) && all(args[i] in keys for i in 1:2:length(args)) || error("invalid sign audit options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in keys) || error("required audit options")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty");mkpath(output)
    rows=_minimal_csv(joinpath(option("--manifest"),"full106.csv"));length(rows)==106 || error("frozen full106 required")
    data=load_control_dataset([option("--teacher-data"),option("--dagger-data"),option("--new-data")];target=:desired);dev=scale_subset(data,rows;split=:validation)
    selected=_minimal_csv(joinpath(option("--manifest"),"selected48.csv"));ids=Set(r["index"] for r in selected);summary=Dict{String,Any}[]
    for arm in ("old_two","new_twelve")
        model=deserialize(joinpath(option("--stage"),"run-v1/fits",arm,"diagnostic-policy.jls"))["model"];before=fit_parameter_hash(model)
        normal=visual_actions(model,dev.images,dev.speeds,dev.commands);normal==visual_actions(model,dev.images,dev.speeds,dev.commands) || error("fixed input output differs")
        folder=joinpath(output,arm);mkpath(folder)
        expected=_minimal_csv(joinpath(option("--stage"),"run-v1/fits",arm,"final-development.csv"));lookup=Dict(r["source_index"]=>r for r in expected)
        historicalrows=_minimal_csv(joinpath(option("--stage"),"run-v1/selection","development.csv"));historical=scale_subset(data,historicalrows;split=:validation)
        historicalpred=visual_actions(model,historical.images,historical.speeds,historical.commands)
        oldindex=Dict(r["index"]=>i for (i,r) in enumerate(historicalrows));fullindex=Dict(r["index"]=>i for (i,r) in enumerate(rows))
        exact=true;max_batch_delta=0f0
        open(joinpath(folder,"reproduction.csv"),"w") do io
            println(io,"index,expected_steer,batch96_steer,batch106_steer,batch96_exact,batch_steer_abs_delta")
            for (j,r) in enumerate(historicalrows)
                saved=parse.(Float32,[lookup[r["index"]]["steer_pred"],lookup[r["index"]]["drive_pred"]]);same=all(historicalpred[:,j].==saved);exact &= same
                i=get(fullindex,r["index"],0);value=i==0 ? "missing" : normal[1,i];delta=i==0 ? 0f0 : maximum(abs.(normal[:,i].-historicalpred[:,j]));max_batch_delta=max(max_batch_delta,delta)
                println(io,join((r["index"],saved[1],historicalpred[1,j],value,same,delta),","))
            end
        end
        exact || error("original96 same-order saved prediction changed")
        open(joinpath(folder,"predictions.csv"),"w") do io
            println(io,"index,side,episode,source_frame,selected48,speed,command,target_steer,raw_steer,raw_drive,requested_steer,hypothetical_submitted_steer,original_previous_steer,historical96_steer")
            for (i,r) in enumerate(rows)
                request=route_policy_control(model,route_observation(dev.images[:,:,:,i],dev.speeds[i],2));previous=parse(Float64,r["previous_actual"]);limited=limited_contract_control(request,previous)
                old=get(oldindex,r["index"],0);historicalvalue=old==0 ? "missing" : historicalpred[1,old]
                println(io,join((r["index"],r["side"],r["episode"],r["source_frame"],r["index"] in ids,dev.speeds[i],2,dev.labels[1,i],normal[1,i],normal[2,i],request[1],limited[1],previous,historicalvalue),","))
            end
        end
        open(joinpath(folder,"counterfactual.csv"),"w") do io
            println(io,"index,side,speed_mode,command,steer,drive")
            for (label,speed) in [("actual",dev.speeds),("zero",fill(0f0,106)),("onehalf",fill(1.5f0,106)),("three",fill(3f0,106))],command in 1:3
                c=zeros(Float32,3,106);c[command,:].=1f0;y=visual_actions(model,dev.images,speed,c)
                label=="actual" && command==2 && y!=normal && error("baseline context repeat changed")
                for (i,r) in enumerate(rows);println(io,join((r["index"],r["side"],label,command,y[:,i]...),","));end
            end
        end
        trainrows=_minimal_csv(joinpath(option("--stage"),"run-v1/selection",arm*".csv"));train=scale_subset(data,trainrows)
        latent=model.encoder(dev.images);trainlatent=model.encoder(train.images)
        open(joinpath(folder,"neighbors.csv"),"w") do io
            println(io,"index,side,scope,metric,train_index,train_episode,distance,train_target,train_cte,train_heading,train_speed")
            for (i,r) in enumerate(rows),scope in ("all","learner"),metric in ("pixel_rms","encoder_l2")
                options=findall(j->trainrows[j]["side"]==r["side"] && (scope=="all" || trainrows[j]["driver"]=="learner"),eachindex(trainrows))
                distance(j)=metric=="pixel_rms" ? sqrt(mean(abs2,dev.images[:,:,:,i].-train.images[:,:,:,j])) : sqrt(sum(abs2,latent[:,i].-trainlatent[:,j]))
                distances=distance.(options);at=argmin(distances);j=options[at];n=trainrows[j]
                println(io,join((r["index"],r["side"],scope,metric,n["index"],n["episode"],distances[at],n["desired_steer"],n["cte"],n["heading"],n["speed"]),","))
            end
        end
        fit_parameter_hash(model)==before || error("audit mutated model")
        push!(summary,Dict("arm"=>arm,"parameter_sha256"=>before,"original96_saved_exact"=>true,"max_96_vs106_both_outputs_delta"=>max_batch_delta,"fixed106_exact"=>true,"normal_frames"=>106,"context_forwards_frames"=>1272,"neighbor_rows"=>424,"model_unchanged"=>true))
    end
    open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>summary,"fits"=>0,"carla"=>0,"heldout"=>0);sorted=true);end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && sign_audit_main()
