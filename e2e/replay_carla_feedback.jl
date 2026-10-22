#!/usr/bin/env julia
include("run_carla_recovery.jl")
function _feedback_csv(path)
    rows=split.(readlines(path),",");[Dict(rows[1].=>r) for r in rows[2:end]]
end
function _feedback_rgb(path;ppm=false)
    raw=open(path) do io
        if ppm
            readline(io)=="P6" && readline(io)=="64 40" && readline(io)=="255" || error("native PPM header required")
        end
        read(io)
    end
    length(raw)==64*40*3 || error("native camera byte count")
    Float32.(permutedims(reshape(raw,3,64,40),(2,3,1)))./255f0
end
function replay_feedback_main(args=ARGS)
    if "--help" in args
        println("Read-only --checkpoint <frozen raw> --evidence <right-stage root> --output <empty dir>; no fitting or simulator");return
    end
    allowed=Set(["--checkpoint","--evidence","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid replay options")
    option(k,d)=carla_option(args,k,d);output=option("--output","");isempty(output) && error("output required")
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    saved=deserialize(option("--checkpoint",""));model=saved["model"]
    get(saved,"backend","")=="carla-road" && model isa VisualDrivingPolicy || error("trusted raw road checkpoint required")
    root=abspath(option("--evidence",""));mkpath(output);results=Dict{String,Any}[]
    open(joinpath(output,"frames.csv"),"w") do io
        println(io,"episode,driver,step,source_frame,target_frame,speed,command,teacher_desired,raw_network_steer,raw_network_drive,offline_steer,online_steer,executed_steer,next_cte,next_heading,source_sha256")
        folders=[(d,false) for d in sort(readdir(joinpath(root,"diagnosis-v1/episodes");join=true)) if isdir(d)]
        append!(folders,[(d,true) for d in sort(readdir(joinpath(root,"comparison-v1/development-original");join=true)) if isdir(d)])
        for (folder,development) in folders
            rows=_feedback_csv(joinpath(folder,"trace.csv"));maximum_error=0.;exact=0;raw_saturation=0;previous_target=-1
            for row in rows
                step=parse(Int,row["step"]);source=parse(Int,row["source_frame"]);target=parse(Int,row["target_frame"])
                target==source+1 && (previous_target==-1 || source==previous_target) || error("replay frame linkage")
                previous_target=target
                image=_feedback_rgb(joinpath(folder,"frame"*lpad(step,5,'0')*(development ? ".ppm" : ".rgb"));ppm=development)
                hash=JuliaFunE2E._image_hash(image);hash==row["policy_sha256"]==row["source_sha256"] || error("replay input pixels changed")
                speed=parse(Float32,row["speed"]);command=development ? 2 : parse(Int,row["command"])
                obs=route_observation(image,speed,command);offline=route_policy_control(model,obs)
                raw=JuliaFunE2E.visual_actions(model,reshape(image,64,40,3,1),Float32[speed],reshape(Float32[0,1,0],3,1))[:,1]
                prefix=development ? "requested_" : "predicted_"
                online=Tuple(parse.(Float32,[row[prefix*k] for k in ("steer","throttle","brake")]))
                err=maximum(abs.(Float64.(offline).-Float64.(online)));maximum_error=max(maximum_error,err);exact+=offline==online
                err<=2e-6 || error("offline/online policy differs")
                raw_saturation+=abs(raw[1])>.7
                desired=development ? "unavailable" : row["static_desired"]
                executed=row[development ? "applied_steer" : "executed_steer"]
                cte=row[development ? "cte" : "next_cte"];heading=row[development ? "heading" : "next_heading"]
                println(io,join((basename(folder),development ? "learner" : split(basename(folder),"-")[1],step,source,target,speed,command,desired,raw...,offline[1],online[1],executed,cte,heading,hash),","))
            end
            push!(results,Dict("episode"=>basename(folder),"frames"=>length(rows),"exact_actions"=>exact,"maximum_action_difference"=>maximum_error,"raw_network_steer_saturation"=>raw_saturation))
        end
    end
    open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("episodes"=>results,"frames"=>sum(r["frames"] for r in results),"fits"=>0,"actions"=>0,"heldout"=>false);sorted=true);end
    println(results);flush(stdout)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && replay_feedback_main()
