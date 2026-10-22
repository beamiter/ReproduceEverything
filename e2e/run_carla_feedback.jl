#!/usr/bin/env julia
include("run_carla_recovery.jl")
function feedback_main(args=ARGS)
    if "--help" in args
        println("Bounded --checkpoint --catalog --client-path --output;18 diagnostic episodes,0 fits,no held-out/publish");return
    end
    allowed=Set(["--checkpoint","--catalog","--client-path","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid feedback options")
    option(k,d)=carla_option(args,k,d);output=option("--output","");isempty(output) && error("output required")
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    saved=deserialize(option("--checkpoint",""));get(saved,"backend","")=="carla-road" && saved["model"] isa VisualDrivingPolicy || error("trusted frozen raw model required")
    session=start_recovery(option("--catalog","");client_path=option("--client-path",nothing),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
    mkpath(output);results=Dict{String,Any}[]
    try
        for (i,id) in enumerate(("left_center","right_center"))
            reference=NTuple{3,Float32}[]
            for mode in (:normal,:black,:frozen,:shuffle,:speed_only,:fixed,:teacher_shadow,:action_replay,:teacher_pulse)
                dir=joinpath(output,"$mode-$id");out=feedback_episode!(session,saved["model"],dir;case_id=id,seed=420000+i,mode,reference)
                mode===:normal && (reference=out.requests)
                push!(results,carla_toml(out.result))
                open(joinpath(output,"metrics.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed"=>length(results),"requested"=>18,"fits"=>0);sorted=true);end
                ffmpeg=Sys.which("ffmpeg");ffmpeg!==nothing && run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $(joinpath(dir,"frame%05d.ppm")) -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $(joinpath(dir,"camera.mp4"))`)
                println(results[end]);flush(stdout)
            end
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && feedback_main()
