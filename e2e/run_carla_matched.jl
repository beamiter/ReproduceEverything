#!/usr/bin/env julia
include("run_carla_ratio.jl")

function matched_subset(data,rows;split=:train)
    subset=scale_subset(data,rows;split)
    for (i,row) in enumerate(rows)
        haskey(row,"policy_input_hash") && scale_input_hash(subset,i)!=row["policy_input_hash"] && error("actual selected policy input changed")
    end
    subset
end

function matched_isolation(train,rows,development,devrows)
    length(rows)==128 && length(devrows)==96 || error("frozen matched dimensions")
    for (indices,side,driver) in [(1:56,"left","teacher"),(57:64,"left","learner"),(65:120,"right","teacher"),(121:128,"right","learner")]
        all(rows[i]["side"]==side && rows[i]["driver"]==driver && rows[i]["role"]=="train" for i in indices) || error("frozen slot ordering or role changed")
    end
    hashes=Set(scale_input_hash(train,i) for i in 1:128);dh=Set(scale_input_hash(development,i) for i in 1:96)
    length(hashes)==128 && length(dh)==96 || error("repeated actual input")
    isempty(intersect(hashes,dh)) || error("actual input leakage")
    rgb=Set(r["tensor_sha256"] for r in rows);length(rgb)==128 || error("repeated RGB")
    isempty(intersect(rgb,Set(r["tensor_sha256"] for r in devrows))) || error("RGB leakage")
    isempty(intersect(Set(r["episode"] for r in rows),Set(r["episode"] for r in devrows))) || error("episode leakage")
    Dict("unique_inputs"=>128,"unique_rgb"=>128,"development_inputs"=>96,"cross_input"=>0,"cross_rgb"=>0,"cross_episode"=>0)
end

function matched_main(args=ARGS)
    if "--help" in args;println("Frozen matched128 four-source fit only: --plan <frozen paths.toml> --output <empty>; no selection or simulator");return;end
    allowed=Set(["--plan","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid matched fit options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in allowed) || error("matched fit options required")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    plan=TOML.parsefile(option("--plan"));length(plan["sources"])==4 || error("four ordered audited sources required")
    hashfile(p)=bytes2hex(JuliaFunE2E.sha256(read(p)))
    for key in ("old_manifest","new_manifest","development","checkpoint")
        hashfile(plan[key])==plan[key*"_sha256"] || error("frozen file changed: "*key)
    end
    data=load_control_dataset(plan["sources"];target=:desired)
    data.unique_samples==8764 || error("four-source global index budget changed")
    devrows=_minimal_csv(plan["development"]);all(r["role"]=="development" for r in devrows) || error("development role changed")
    development=matched_subset(data,devrows;split=:validation)
    rowsets=[_minimal_csv(plan[k]) for k in ("old_manifest","new_manifest")]
    trains=[matched_subset(data,rows) for rows in rowsets]
    isolation=[matched_isolation(train,rows,development,devrows) for (train,rows) in zip(trains,rowsets)]
    teacher_slots=[1:56;65:120]
    all(rowsets[1][i]["index"]==rowsets[2][i]["index"] for i in teacher_slots) || error("common teacher slots changed")
    for key in (:images,:speeds,:labels,:commands)
        a=getproperty(trains[1],key);b=getproperty(trains[2],key)
        selectdim(a,ndims(a),teacher_slots)==selectdim(b,ndims(b),teacher_slots) || error("common teacher tensors changed")
    end
    initial=deserialize(plan["checkpoint"])["model"]
    fit_parameter_hash(initial)=="113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294" || error("fresh shared initialization changed")
    mkpath(output);open(joinpath(output,"isolation.toml"),"w") do io
        TOML.print(io,Dict("sources"=>plan["sources"],"loaded_frames"=>data.unique_samples,"arms"=>isolation,"teacher_slots_exact"=>true,"development_role"=>"used diagnostic,not new test");sorted=true)
    end
    results=Dict{String,Any}[]
    for (arm,train,rows) in zip(("old_two","new_six"),trains,rowsets)
        folder=joinpath(output,arm);mkpath(folder)
        result=open(joinpath(folder,"sampling.csv"),"w") do log
            println(log,"epoch,slot_permutation_sha256,sample_order_sha256,left_draws,learner_draws")
            sampler=(epoch,rng,n)->ratio_order(epoch,rng,n,:recovery3x;log)
            scale_fit(initial,train,development,rows,devrows,folder;maxupdates=800,maxseconds=180,epoch_order=sampler,stop_on_train_success=false)
        end
        push!(results,merge(result,Dict("arm"=>arm)))
        open(joinpath(output,"summary.toml"),"w") do io
            TOML.print(io,Dict("results"=>results,"completed"=>length(results),"heldout"=>0,"carla"=>0);sorted=true)
        end
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && matched_main()
