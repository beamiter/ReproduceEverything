#!/usr/bin/env julia
include("run_carla_matched.jl")

function coverage_features(model,images,speeds,commands)
    features=Dict{String,Matrix{Float32}}()
    value=images;n=size(images,4)
    for i in 1:3
        value=model.encoder[i](value);features["conv"*string(i)]=reshape(value,:,n)
    end
    value=model.encoder[5](model.encoder[4](value));features["dense48"]=value
    context=vcat(value,reshape(speeds,1,:)./8f0,commands)
    hidden=model.head[1](context);features["head32"]=hidden
    features["actions"]=tanh.(model.head[2](hidden))
    features
end

function coverage_main(args=ARGS)
    if "--help" in args;println("Fixed240-image checkpoint features only: --plan <frozen paths.toml> --output <empty>; four forward passes,no gradients or simulator");return;end
    allowed=Set(["--plan","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid coverage options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in allowed) || error("coverage options required")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    plan=TOML.parsefile(option("--plan"));paths=TOML.parsefile(plan["data_plan"])
    digest(p)=bytes2hex(JuliaFunE2E.sha256(read(p)))
    for (p,h) in zip(plan["input_paths"],plan["input_sha256"]);digest(p)==h || error("frozen coverage input changed");end
    data=load_control_dataset(paths["sources"];target=:desired);data.unique_samples==8764 || error("source offset changed")
    devrows=_minimal_csv(paths["development"]);dev=matched_subset(data,devrows;split=:validation)
    for key in ("old_manifest","new_manifest")
        rows=_minimal_csv(paths[key]);matched_isolation(matched_subset(data,rows),rows,dev,devrows)
    end
    rows=_minimal_csv(plan["union_manifest"]);length(rows)==240 || error("fixed union count")
    # The union is read only; its TRAIN/development roles are metadata, never fit.
    selected=matched_subset(data,rows;split=:validation)
    length(Set(parse(Int,r["index"]) for r in rows))==240 || error("repeated union index")
    all(==(2),[parse(Int,r["command"]) for r in rows]) || error("navigation context changed")
    mkpath(output);records=Dict{String,Any}[];forwards=0
    for arm in ("old_two","new_six")
        checkpoint=plan[arm*"_checkpoint"];saved=deserialize(checkpoint);model=saved["model"];before=fit_parameter_hash(model)
        features=coverage_features(model,selected.images,selected.speeds,selected.commands);forwards+=1
        direct=visual_actions(model,selected.images,selected.speeds,selected.commands);forwards+=1
        features["actions"]==direct || error("manual layer path changed actual policy outputs")
        folder=joinpath(output,arm);mkpath(folder);files=Dict{String,Any}[]
        for name in ("conv1","conv2","conv3","dense48","head32","actions")
            values=features[name];all(isfinite,values) || error("nonfinite features")
            path=joinpath(folder,name*".f32");write(path,vec(values));push!(files,Dict("name"=>name,"dimensions"=>size(values,1),"samples"=>size(values,2),"file"=>name*".f32","sha256"=>digest(path),"layout"=>"Float32 column-major feature-by-sample"))
        end
        fit_parameter_hash(model)==before || error("read-only checkpoint mutated")
        record=Dict("arm"=>arm,"checkpoint_parameter_sha256"=>before,"manual_direct_outputs_exact"=>true,"files"=>files)
        open(joinpath(folder,"features.toml"),"w") do io;TOML.print(io,record;sorted=true);end
        push!(records,record);println(arm," features complete");flush(stdout)
    end
    forwards==4 || error("unexpected inference count")
    open(joinpath(output,"summary.toml"),"w") do io
        TOML.print(io,Dict("samples"=>240,"forwards"=>forwards,"sample_model_passes"=>960,"gradients"=>0,"optimizer_steps"=>0,"records"=>records,"camera_shape"=>[64,40,3],"speed_unit"=>"m/s,model divided by8","navigation"=>2);sorted=true)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && coverage_main()
