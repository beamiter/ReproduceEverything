#!/usr/bin/env julia
# Recompute frozen policy outputs from native PPM records; no simulator or fit.
include("replay_carla_feedback.jl")
function replay_camera_main(args=ARGS)
    if "--help" in args
        println("Read-only --checkpoint <trusted frozen raw policy> --run <camera experiment> --output <new TOML file>; no CARLA or training");return
    end
    allowed=Set(["--checkpoint","--run","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid camera replay options")
    option(k)=carla_option(args,k,"")
    all(!isempty(option(k)) for k in allowed) || error("checkpoint, run and output required")
    output=option("--output");ispath(output) && error("output already exists")
    saved=deserialize(option("--checkpoint"));model=saved["model"]
    get(saved,"backend","")=="carla-road" && model isa VisualDrivingPolicy || error("trusted raw road checkpoint required")
    root=abspath(option("--run"));isfile(joinpath(root,"outcome.json")) || error("completed native run required")
    results=Dict{String,Any}[]
    for folder in sort(readdir(joinpath(root,"episodes");join=true))
        isdir(folder) || continue
        rows=_feedback_csv(joinpath(folder,"policy.csv"));maximum_error=0.;raw_error=0.;exact=0
        for row in rows
            image=_feedback_rgb(joinpath(folder,"frame"*lpad(row["step"],5,'0')*".ppm");ppm=true)
            JuliaFunE2E._image_hash(image)==row["policy_sha256"] || error("camera replay tensor mismatch")
            speed=parse(Float32,row["speed"]);command=parse(Int,row["command"])
            control=route_policy_control(model,route_observation(image,speed,command))
            logged=Tuple(parse.(Float32,[row["shadow_"*x] for x in ("steer","throttle","brake")]))
            err=maximum(abs.(Float64.(control).-Float64.(logged)));maximum_error=max(maximum_error,err);exact+=control==logged
            intent=zeros(Float32,3,1);intent[command]=1
            raw=JuliaFunE2E.visual_actions(model,reshape(image,64,40,3,1),Float32[speed],intent)[:,1]
            raw_error=max(raw_error,maximum(abs.(Float64.(raw).-parse.(Float64,[row["raw_network_steer"],row["raw_network_drive"]]))))
            maximum_error<=2e-6 && raw_error<=2e-6 || error("online/offline camera-policy difference")
        end
        push!(results,Dict("episode"=>basename(folder),"frames"=>length(rows),"exact_actions"=>exact,"maximum_action_difference"=>maximum_error,"maximum_raw_output_csv_difference"=>raw_error))
    end
    length(results)==24 && all(r["frames"]==40 for r in results) || error("24 complete camera episodes required")
    open(output,"w") do io
        TOML.print(io,Dict("episodes"=>results,"frames"=>sum(r["frames"] for r in results),"fits"=>0,"actions"=>0);sorted=true)
    end
    println("Camera policy replay: ",sum(r["exact_actions"] for r in results),"/960 exact actions, no simulator actions or fitting")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && replay_camera_main()
