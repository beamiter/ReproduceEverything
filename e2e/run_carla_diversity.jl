#!/usr/bin/env julia
include("run_carla_ratio.jl")
function diversity_main(args=ARGS)
    if "--help" in args;println("Bounded independent learner-state collection or frozen128 source-diversity fit; no publish");return;end
    allowed=Set(["--action","--catalog","--client-path","--checkpoint","--output","--teacher-data","--dagger-data","--new-data","--manifest-dir"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid diversity options")
    option(k)=carla_option(args,k,"");action=option("--action");action in ("collect","fit") || error("action required")
    output=option("--output");isempty(output) && error("output required");isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    model=deserialize(option("--checkpoint"))["model"]
    if action=="collect"
        ids=[side*"_div_"*tag for side in ("left","right") for tag in ("a","b","c","d","e","f")]
        session=start_recovery(option("--catalog");client_path=option("--client-path"),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
        mkpath(output)
        try
            # Separate timing proof, leaving the audited dual-target CSV schema compatible.
            open(joinpath(output,"timing.csv"),"w") do io
                println(io,"episode,case,driver,step,source_frame,target_frame,source_time,target_time,recovery_time,next_cte,next_heading,next_terminal")
                audit=(current,next,info,request,ep,id,who,step)->println(io,join((ep,id,who,step,current.camera.id,next.camera.id,current.camera.timestamp,next.camera.timestamp,next.recovery_time,next.signed_cte,next.signed_heading,next.terminal),","))
                collect_control_contract!(session,joinpath(output,"data");case_ids=ids,seedbase=780000,driver=:learner,model,maxsteps=100,sample_audit=audit)
            end
        finally
            close_carla!(session)
        end
        return
    end
    root=option("--manifest-dir");mkpath(output)
    data=load_control_dataset([option("--teacher-data"),option("--dagger-data"),option("--new-data")];target=:desired)
    devrows=_minimal_csv(joinpath(root,"development.csv"));dev=scale_subset(data,devrows;split=:validation)
    fit_parameter_hash(model)=="113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294" || error("fresh initial parameters changed")
    results=Dict{String,Any}[];inputsets=Dict{String,Any}()
    for arm in ("old_two","new_twelve")
        rows=_minimal_csv(joinpath(root,arm*".csv"));length(rows)==128 && length(devrows)==96 || error("frozen dimensions")
        for (indices,side,driver) in [(1:56,"left","teacher"),(57:64,"left","learner"),(65:120,"right","teacher"),(121:128,"right","learner")]
            all(rows[i]["side"]==side && rows[i]["driver"]==driver && rows[i]["role"]=="train" for i in indices) || error("training roles/order")
        end
        isempty(intersect(Set(r["episode"] for r in rows),Set(r["episode"] for r in devrows))) || error("episode leak")
        train=scale_subset(data,rows)
        hashes=Set(scale_input_hash(train,i) for i in 1:128);dh=Set(scale_input_hash(dev,i) for i in 1:96)
        isempty(intersect(hashes,dh)) && isempty(intersect(Set(r["tensor_sha256"] for r in rows),Set(r["tensor_sha256"] for r in devrows))) || error("actual input/RGB leak")
        inputsets[arm]=Dict("unique_inputs"=>length(hashes),"cross_development_inputs"=>0,"cross_development_rgb"=>0,"cross_development_episodes"=>0)
        folder=joinpath(output,arm);mkpath(folder)
        result=open(joinpath(folder,"sampling.csv"),"w") do log
            println(log,"epoch,slot_permutation_sha256,sample_order_sha256,left_draws,learner_draws")
            sampler=(epoch,rng,n)->ratio_order(epoch,rng,n,:recovery3x;log)
            scale_fit(model,train,dev,rows,devrows,folder;maxupdates=800,maxseconds=180,epoch_order=sampler,stop_on_train_success=false)
        end
        push!(results,merge(result,Dict("arm"=>arm)))
        open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed"=>length(results),"heldout"=>0,"isolation"=>inputsets);sorted=true);end
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && diversity_main()
