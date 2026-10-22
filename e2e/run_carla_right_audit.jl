#!/usr/bin/env julia
include("run_carla_recovery.jl")
function right_audit_main(args=ARGS)
    if "--help" in args
        println("Bounded collect-only curve audit: --checkpoint --catalog --client-path --output; no fit/test/publish");return
    end
    allowed=Set(["--checkpoint","--catalog","--client-path","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid audit options")
    option(k,d)=carla_option(args,k,d)
    output=abspath(option("--output",""));haskey(Dict(zip(args[1:2:end],args[2:2:end])),"--output") || error("output required")
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    saved=deserialize(option("--checkpoint",""));get(saved,"backend","")=="carla-road" || error("trusted road model required")
    model=saved["model"];catalog=option("--catalog","")
    session=start_recovery(catalog;client_path=option("--client-path",nothing),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
    mkpath(output);results=Dict{String,Any}[]
    try
        for (index,id) in enumerate(("left_center","right_center")),driver in (:teacher,:learner)
            dir=joinpath(output,"$driver-$id");row=carla_toml(audit_curve_episode!(session,model,dir;case_id=id,seed=390000+index,driver));push!(results,row)
            open(joinpath(output,"metrics.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed"=>length(results));sorted=true);end
            ffmpeg=Sys.which("ffmpeg")
            ffmpeg!==nothing && run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $(joinpath(dir,"frame%05d.ppm")) -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $(joinpath(dir,"camera.mp4"))`)
            println(row);flush(stdout)
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && right_audit_main()
