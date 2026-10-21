#!/usr/bin/env julia
# Real-camera/actuator plumbing demonstration, explicitly NOT learned driving.
include("run_carla.jl")
using Statistics

function carla_loop_proof(args=ARGS)
    if "--help" in args
        println("julia --project=e2e e2e/carla_loop_proof.jl --client-path ../carla-client --port 25200 --output e2e/artifacts/carla-first-loop")
        return
    end
    allowed=Set(["--client-path","--port","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid options; use --help")
    client=carla_option(args,"--client-path",nothing)
    client===nothing && error("--client-path is required")
    output=abspath(carla_option(args,"--output",joinpath(@__DIR__,"artifacts","carla-first-loop")))
    isdir(output) && !isempty(readdir(output)) && error("proof output must be empty")
    mkpath(output)
    Random.seed!(14821)
    model=VisualDrivingPolicy()
    # An explicit forward bias makes actuator feedback observable before training.
    model.head[2].weight[1,:].*=0.1f0
    model.head[2].bias[2]=0.5f0
    session=start_carla(;client_path=client,port=parse(Int,carla_option(args,"--port","25200")),
        timeout=20,exclusive=true,expected_map="Town01")
    try
        # Brake-held counterfactual separates commanded motion from spawn
        # settling, gravity and camera auto-exposure changes.
        stopped=reset_carla!(session;seed=11111,spawn_index=0)
        brake_initial_frame=stopped.id
        stationary_speeds=Float32[]
        for _ in 1:60
            stopped=step_carla!(session,(0f0,0f0,1f0))
            push!(stationary_speeds,stopped.speed)
        end
        stationary_late_speed=mean(stationary_speeds[end-9:end])
        open(joinpath(output,"brake-baseline-speeds.csv"),"w") do io
            println(io,"step,speed")
            for (i,speed) in enumerate(stationary_speeds);println(io,"$i,$speed");end
        end
        initial=reset_carla!(session;seed=11111,spawn_index=0)
        var(initial.image)>1f-4 || error("camera pixels lack scene variation")
        current=initial;speeds=Float32[];deltas=Float64[];changes=Float64[]
        open(joinpath(output,"controls.csv"),"w") do io
            println(io,"step,source_frame,target_frame,target_time,speed,commanded_steer,commanded_throttle,commanded_brake,pixel_mse")
            for step in 1:60
                obs=carla_observation(current)
                command=carla_policy_control(model,obs)
                write_rgb_ppm(joinpath(output,"frame"*lpad(step,5,'0')*".ppm"),obs.image)
                next=step_carla!(session,command)
                change=mean(abs2,next.image.-current.image)
                push!(speeds,next.speed);push!(deltas,next.timestamp-current.timestamp);push!(changes,change)
                println(io,join((step,current.id,next.id,next.timestamp,next.speed,command...,change),","))
                current=next
            end
        end
        late_speed=mean(speeds[end-9:end])
        distance=.05*sum(speeds)
        late_speed>stationary_late_speed+.5f0 && distance>1. || error("commanded movement not distinguished from stationary baseline")
        maximum(changes)>0 || error("camera feedback did not change")
        maximum(abs.(deltas.-.05))<1e-5 || error("fixed timestep not preserved")
        normal=carla_policy_control(model,carla_observation(initial))
        black=carla_policy_control(model,visual_observation(zeros(Float32,size(initial.image)),initial.speed))
        result=Dict("backend"=>"real CARLA 0.9.16","policy"=>"untrained forward-biased CNN; no learned-driving claim",
            "initial_frame"=>initial.id,"last_frame"=>current.id,"steps"=>60,"max_speed"=>maximum(speeds),
            "brake_baseline_late_speed"=>stationary_late_speed,"policy_late_speed"=>late_speed,
            "brake_baseline_steps"=>60,"brake_baseline_initial_frame"=>brake_initial_frame,
            "brake_baseline_last_frame"=>stopped.id,"brake_baseline_collisions"=>stopped.collisions,
            "speed_integrated_distance_estimate_m"=>distance,
            "initial_pixel_variance"=>var(initial.image),"max_pixel_mse_between_steps"=>maximum(changes),
            "image_vs_black_control_difference"=>maximum(abs.(normal.-black)),"max_dt_error"=>maximum(abs.(deltas.-.05)),
            "collisions"=>current.collisions,"lane_invasions"=>current.lane_invasions)
        open(joinpath(output,"proof.toml"),"w") do io;TOML.print(io,result;sorted=true);end
        println(result)
        ffmpeg=Sys.which("ffmpeg")
        if ffmpeg!==nothing
            run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $(joinpath(output,"frame%05d.ppm")) -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $(joinpath(output,"camera.mp4"))`)
        end
    finally
        close_carla!(session)
    end
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && carla_loop_proof()
