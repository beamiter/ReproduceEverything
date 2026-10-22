#!/usr/bin/env julia
include("run_carla_recovery.jl")
function camera_main(args=ARGS)
    if "--help" in args
        println("24 inference-only real-camera repeats; --checkpoint --catalog --reference --client-path --output; no fit or learned controls");return
    end
    allowed=Set(["--checkpoint","--catalog","--reference","--client-path","--output","--schedule"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid camera options")
    option(k,d)=carla_option(args,k,d);output=option("--output","");isempty(output) && error("output required")
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    saved=deserialize(option("--checkpoint",""));get(saved,"backend","")=="carla-road" && saved["model"] isa VisualDrivingPolicy || error("trusted frozen raw policy required")
    references=Dict{String,Vector{NTuple{3,Float32}}}()
    for id in ("left_center","right_center")
        lines=split.(readlines(joinpath(option("--reference",""),"normal-$id","trace.csv")),",");rows=[Dict(lines[1].=>r) for r in lines[2:end]]
        length(rows)>=40 || error("40 recorded control requests required")
        references[id]=[Tuple(parse.(Float32,[r["requested_"*k] for k in ("steer","throttle","brake")])) for r in rows[1:40]]
    end
    schedule=TOML.parsefile(option("--schedule",""))["runs"]
    length(schedule)==24 && length(Set((r["case_id"],r["profile"],r["repetition"]) for r in schedule))==24 || error("frozen 24-run schedule required")
    all(r->r["case_id"] in ("left_center","right_center") && r["profile"] in ("baseline","cloudless","no_postprocess","cloudless_no_postprocess") && r["repetition"] in 1:3,schedule) || error("invalid camera schedule")
    mkpath(output);results=Dict{String,Any}[]
    for spec in schedule
        id,profile,repetition=spec["case_id"],spec["profile"],spec["repetition"]
        seed=id=="left_center" ? 420001 : 420002;dir=joinpath(output,"$profile-$id-r$repetition");mkpath(dir)
        session=JuliaFunE2E.start_carla(;sidecar_path=joinpath(@__DIR__,"carla","camera_audit_sidecar.py"),
            sidecar_args=["--catalog",abspath(option("--catalog","")),"--camera-profile",profile,"--audit-output",abspath(joinpath(dir,"sensor"))],
            protocol="JFRECOVERY1",client_path=option("--client-path",nothing),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
        current=nothing;steps=0
        try
            current=reset_recovery!(session;seed,case_id=id,mode=:infer)
            open(joinpath(dir,"policy.csv"),"w") do io
                println(io,"step,source_frame,target_frame,speed,command,raw_network_steer,raw_network_drive,shadow_steer,shadow_throttle,shadow_brake,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,policy_sha256")
                for step in 1:40
                    obs=route_observation(current);shadow=route_policy_control(saved["model"],obs);intent=reshape(Float32[0,1,0],3,1)
                    raw=JuliaFunE2E.visual_actions(saved["model"],reshape(obs.image,64,40,3,1),Float32[obs.speed],intent)[:,1]
                    write_rgb_ppm(joinpath(dir,"frame"*lpad(step,5,'0')*".ppm"),obs.image)
                    request=references[id][step];next=step_recovery!(session,request)
                    next.camera.id==current.camera.id+1 || error("camera repeat frame mismatch")
                    println(io,join((step,current.camera.id,next.camera.id,obs.speed,obs.command,raw...,shadow...,request...,next.applied...,JuliaFunE2E._image_hash(obs.image)),","))
                    steps=step;current=next;current.terminal!=0 && break
                end
            end
        finally
            close_carla!(session)
        end
        row=Dict("profile"=>profile,"case_id"=>id,"repetition"=>repetition,"seed"=>seed,"steps"=>steps,"terminal"=>current.terminal,"route_completion"=>min(current.s/current.total,1.),"collisions"=>current.camera.collisions,"lane_invasions"=>current.camera.lane_invasions)
        push!(results,row);open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed"=>length(results),"requested"=>24,"fits"=>0);sorted=true);end
        ffmpeg=Sys.which("ffmpeg");ffmpeg!==nothing && run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $(joinpath(dir,"frame%05d.ppm")) -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $(joinpath(dir,"camera.mp4"))`)
        println(row);flush(stdout)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && camera_main()
