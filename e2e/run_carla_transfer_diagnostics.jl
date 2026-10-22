#!/usr/bin/env julia
# Training/development-only observations; truth is logged, never a model input.
include("run_carla_recovery.jl")

function transfer_diagnostics(args=ARGS)
    if "--help" in args
        println("--catalog <development manifest> --client-path <wheel> --checkpoints <baseline,road1,road2> --cases <four development cases> --output <empty directory>");return
    end
    allowed=Set(["--catalog","--client-path","--checkpoints","--cases","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid diagnostic options")
    option(k,d)=carla_option(args,k,d)
    paths=split(option("--checkpoints",""),",");length(paths)==3 || error("three trusted frozen checkpoints required")
    models=[deserialize(path)["model"] for path in paths]
    cases=split(option("--cases",""),",");length(cases)==4 && length(unique(cases))==4 || error("four development cases required")
    output=abspath(option("--output",""));isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    mkpath(output);results=Dict{String,Any}[]
    session=start_recovery(option("--catalog","");client_path=option("--client-path",nothing),port=25200,
        timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
    try
        for (case_index,id) in enumerate(cases),(driver,weather) in ((:teacher,1),(:teacher,2),(:learner,1))
            seed=260000+100*(weather-1)+case_index
            dir=joinpath(output,"$(driver)-w$(weather)-$id");mkpath(dir)
            current=reset_recovery!(session;case_id=id,seed,mode=:collect)
            initial=current;previous_steer=0f0;steps=0
            open(joinpath(dir,"observations.csv"),"w") do io
                println(io,"step,file,source_frame,target_frame,speed,route_s,cte,heading,teacher_steer,teacher_throttle,teacher_brake,previous_steer,baseline_steer,road1_steer,road2_steer,applied_steer,terminal,source_sha256")
                for step in 1:240
                    label=recovery_teacher(session) # Diagnostic label only, BEFORE advancing.
                    obs=route_observation(current)  # Exactly RGB + measured speed + intent.
                    controls=[route_policy_control(model,obs) for model in models]
                    next=driver===:teacher ? step_recovery!(session) : rollout_recovery!(session,controls[2])
                    next.camera.id==current.camera.id+1 || error("diagnostic frame mismatch")
                    abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5 || error("diagnostic timestep mismatch")
                    driver===:teacher && maximum(abs.(collect(label).-collect(next.applied)))>=1e-5 && error("teacher label/submission mismatch")
                    file="frame"*lpad(step,5,'0')*".rgb"
                    JuliaFunE2E._carla_write_rgb(joinpath(dir,file),obs.image)
                    println(io,join((step,file,current.camera.id,next.camera.id,obs.speed,current.s,current.signed_cte,
                        current.signed_heading,label...,previous_steer,(c[1] for c in controls)...,next.applied[1],next.terminal,JuliaFunE2E._image_hash(obs.image)),","))
                    previous_steer=next.applied[1];current=next;steps=step
                    current.terminal!=0 && break
                end
            end
            record=Dict{String,Any}("case"=>id,"driver"=>string(driver),"weather"=>weather,"seed"=>seed,
                "steps"=>steps,"terminal"=>current.terminal,"success"=>current.terminal==1,
                "initial_cte"=>initial.signed_cte,"initial_heading"=>initial.signed_heading,
                "route_progress"=>current.s,"route_completion"=>min(current.s/current.total,1.),
                "goal_distance"=>current.goal_distance,"collisions"=>current.camera.collisions,"lane_invasions"=>current.camera.lane_invasions)
            push!(results,record)
            open(joinpath(output,"diagnostic.toml"),"w") do io
                TOML.print(io,Dict("purpose"=>"diagnostic only; never load for fitting","max_steps"=>240,"results"=>results);sorted=true)
            end
            println(record);flush(stdout)
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && transfer_diagnostics()
