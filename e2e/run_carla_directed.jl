#!/usr/bin/env julia
include("run_carla_recovery.jl")
function directed_main(args=ARGS)
    if "--help" in args;println("Six TRAIN learner resets only; --catalog --client-path --checkpoint --output; no fit/eval");return;end
    keys=Set(["--catalog","--client-path","--checkpoint","--output"])
    iseven(length(args)) && all(args[i] in keys for i in 1:2:length(args)) || error("invalid directed options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in keys) || error("all directed options required")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty");mkpath(output)
    model=deserialize(option("--checkpoint"))["model"]
    session=start_carla(;client_path=option("--client-path"),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.,
        sidecar_path=joinpath(@__DIR__,"carla","directed_sidecar.py"),sidecar_args=["--catalog",abspath(option("--catalog")),"--audit-output",abspath(joinpath(output,"telemetry"))],protocol="JFRECOVERY1")
    try
        open(joinpath(output,"timing.csv"),"w") do io
            println(io,"episode,case,step,source_frame,target_frame,source_time,target_time,recovery_time,next_cte,next_heading,next_terminal")
            callback=(current,next,info,request,ep,id,who,step)->println(io,join((ep,id,step,current.camera.id,next.camera.id,current.camera.timestamp,next.camera.timestamp,next.recovery_time,next.signed_cte,next.signed_heading,next.terminal),","))
            ids=[s*"_need_"*tag for s in ("left","right") for tag in ("a","b","c")]
            collect_control_contract!(session,joinpath(output,"data");case_ids=ids,seedbase=0,episode_seeds=[321011,321011,321011,321012,321012,321012],driver=:learner,model,maxsteps=100,sample_audit=callback)
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && directed_main()
