#!/usr/bin/env julia
include("replay_carla_feedback.jl")
const SENSITIVITY_REGIONS = (:top, :middle, :bottom, :all)
function sensitivity_image(source,donor,region)
    size(source)==size(donor)==(64,40,3) || throw(ArgumentError("native64x40 RGB required"))
    region in SENSITIVITY_REGIONS || throw(ArgumentError("unknown region"))
    rows=region===:top ? (1:12) : region===:middle ? (13:32) : region===:bottom ? (33:40) : (1:40)
    result=copy(source);result[:,rows,:].=donor[:,rows,:];result
end
function sensitivity_main(args=ARGS)
    if "--help" in args
        println("Fixed development inputs only: --checkpoint --manifest <frozen samples.csv> --output <empty dir>; no simulator or fit");return
    end
    allowed=Set(["--checkpoint","--manifest","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid sensitivity options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in allowed) || error("checkpoint,manifest,output required")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    rows=_feedback_csv(option("--manifest"));length(rows)==960 || error("frozen960 required")
    saved=deserialize(option("--checkpoint"));model=saved["model"]
    get(saved,"backend","")=="carla-road" && model isa VisualDrivingPolicy || error("trusted raw checkpoint required")
    predict(image,row)=Tuple(JuliaFunE2E.visual_actions(model,reshape(image,64,40,3,1),Float32[parse(Float32,row["speed"])],reshape(Float32[0,1,0],3,1))[:,1])
    mapped(raw)=(clamp(raw[1],-.7f0,.7f0),clamp(raw[2],0f0,.6f0),clamp(-raw[2],0f0,1f0))
    images=Dict{String,Array{Float32,3}}();predictions=Dict{String,NTuple{2,Float32}}();mkpath(output)
    exact_repeat=exact_online=0;max_raw_error=0.;calls=0
    open(joinpath(output,"predictions.csv"),"w") do io
        println(io,"id,raw_steer,raw_drive,steer,throttle,brake")
        for row in rows
            row["command"]=="2" || error("fixed route command required")
            image=_feedback_rgb(row["image"];ppm=true);JuliaFunE2E._image_hash(image)==row["tensor_sha256"] || error("frozen tensor hash mismatch")
            raw=predict(image,row);again=predict(image,row);calls+=2
            raw==again || error("fixed input output changed");exact_repeat+=1
            logged=Tuple(parse.(Float32,[row["online_"*k] for k in ("steer","throttle","brake")]))
            mapped(raw)==logged || error("offline/online action differs");exact_online+=1
            max_raw_error=max(max_raw_error,maximum(abs.(Float64.(raw).-parse.(Float64,[row["online_raw_steer"],row["online_raw_drive"]]))))
            max_raw_error<=2e-6 || error("raw recorded output differs")
            images[row["id"]]=image;predictions[row["id"]]=raw
            println(io,join((row["id"],raw...,mapped(raw)...),","))
        end
    end
    pairs=regional=black=0
    open(joinpath(output,"replacements.csv"),"w") do io
        println(io,"source,donor,region,raw_steer,raw_drive")
        open(joinpath(output,"full_donor_controls.csv"),"w") do full
            println(full,"source,donor,raw_steer,raw_drive")
            for a in rows, b in rows
                a["case"]==b["case"] && a["profile"]==b["profile"] && a["step"]==b["step"] && a["repetition"]!=b["repetition"] || continue
                a["speed"]==b["speed"] && a["command"]==b["command"] || error("donor state inputs differ")
                source,donor=images[a["id"]],images[b["id"]]
                sensitivity_image(source,donor,:all)==donor || error("full donor control changed pixels")
                println(full,join((a["id"],b["id"],predictions[b["id"]]...),","));pairs+=1
                for region in (:top,:middle,:bottom)
                    raw=predict(sensitivity_image(source,donor,region),a);calls+=1;regional+=1
                    println(io,join((a["id"],b["id"],region,raw...),","))
                end
            end
        end
    end
    open(joinpath(output,"occlusions.csv"),"w") do io
        println(io,"id,region,raw_steer,raw_drive")
        for row in rows
            row["profile"]=="baseline" || continue
            for region in SENSITIVITY_REGIONS
                raw=predict(sensitivity_image(images[row["id"]],zeros(Float32,64,40,3),region),row);calls+=1;black+=1
                println(io,join((row["id"],region,raw...),","))
            end
        end
    end
    calls==8640 && pairs==1920 && regional==5760 && black==960 || error("diagnostic budget changed")
    open(joinpath(output,"summary.toml"),"w") do io
        TOML.print(io,Dict("frames"=>960,"exact_repeat"=>exact_repeat,"exact_online"=>exact_online,"max_raw_csv_roundtrip"=>max_raw_error,"calls"=>calls,"directed_pairs"=>pairs,"regional_replacements"=>regional,"black_counterfactuals"=>black,"fits"=>0,"native_runs"=>0,"heldout"=>false);sorted=true)
    end
    println("Completed960 fixed frames,8640 calls,5760 regional replacements,960 black counterfactuals; no training or native runs")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && sensitivity_main()
