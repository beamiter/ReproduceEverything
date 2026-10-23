include("run_carla_ready_policy.jl")
function center_dagger_main(args=ARGS)
    allowed=Set(["--action","--plan","--output","--client-path","--collection"]);iseven(length(args))&&all(args[i] in allowed for i in 1:2:length(args))||error("invalid DAgger options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in ("--action","--plan","--output"))||error("DAgger paths required");plan=TOML.parsefile(option("--plan"));for(p,h) in zip(plan["input_paths"],plan["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(p)))==h||error("frozen DAgger source changed");end
    output=abspath(option("--output"));isdir(output)&&!isempty(readdir(output))&&error("output exists");mkpath(output);model=deserialize(plan["checkpoint"])["model"];before=fit_parameter_hash(model)
    if option("--action")=="replay"
        root=option("--collection");data=load_control_dataset([root];target=:desired);rows=_minimal_csv(joinpath(root,"predictions.csv"));n=size(data.images,4);length(rows)==n||error("DAgger replay count")
        for(i,r) in enumerate(rows);scale_input_hash(data,i)==r["policy_input_sha256"]&&JuliaFunE2E._image_hash(data.images[:,:,:,i])==r["source_sha256"]||error("actual learner input changed");end
        raw=visual_actions(model,data.images,data.speeds,data.commands);saved=reduce(hcat,[parse.(Float32,[r["steer"],r["drive"]]) for r in rows]);delta=Float64(maximum(abs.(raw.-saved)));delta<=2e-6||error("learner replay differs");fit_parameter_hash(model)==before||error("generator model changed")
        open(joinpath(output,"proof.toml"),"w") do io;TOML.print(io,Dict("samples"=>n,"offline_batch_forwards"=>1,"maximum_prediction_difference"=>delta,"parameters_unchanged"=>true,"all_actual_input_hashes_match"=>true));end;return
    end
    option("--action")=="collect"||error("DAgger action");session=start_carla(;client_path=option("--client-path"),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.,sidecar_path=joinpath(@__DIR__,"carla","center_dagger_sidecar.py"),sidecar_args=["--catalog",plan["catalog"],"--audit-output",joinpath(output,"telemetry")],protocol="JFRECOVERY1")
    results=Dict{String,Any}[];initial_steering=Float64[];samples=0
    try
      open(joinpath(output,"frames.csv"),"w") do frames
       open(joinpath(output,"control.csv"),"w") do controls
        open(joinpath(output,"predictions.csv"),"w") do predictions
         println(frames,"file,speed,steer,throttle,brake,source_frame,target_frame,episode")
         println(controls,"file,source_frame,target_frame,episode,raw_steer,raw_throttle,raw_brake,desired_steer,desired_throttle,desired_brake,recommended_steer,recommended_throttle,recommended_brake,previous_actual,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,driver,source_sha256")
         println(predictions,"episode,step,source_frame,source_sha256,policy_input_sha256,steer,drive,latency_ms")
         for(ep,id) in enumerate(plan["case_ids"])
            current=reset_recovery!(session;case_id=id,seed=plan["seeds"][ep],mode=:collect);prepared=preparation_status(session);push!(initial_steering,Float64(current.applied[1]));steps=0
            for step in 1:(prepared.ready ? 200 : 0)
                current.terminal!=0&&break
                info=teacher_information(session);info.frame==current.camera.id&&abs(info.previous_actual-current.applied[1])<1e-6||error("current teacher label alignment")
                started=time_ns();shadow=probe_shadow(model,current.camera.image,current.camera.speed,current.command);ms=(time_ns()-started)/1e6;request=ready_policy_control(shadow)
                next=rollout_recovery!(session,request);next.camera.id==current.camera.id+1&&abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5||error("actual learner action timing")
                next.camera.teacher==(0f0,0f0,0f0)||error("teacher transport leaked during learner control");maximum(abs.(collect(next.applied).-collect(limited_contract_control(request,info.previous_actual))))<1e-6||error("learner submission contract")
                hash=JuliaFunE2E._image_hash(current.camera.image);file="episode$(ep)-frame$(current.camera.id).rgb";JuliaFunE2E._carla_write_rgb(joinpath(output,file),current.camera.image)
                println(frames,join((file,current.camera.speed,info.recommended...,current.camera.id,next.camera.id,ep),","));println(controls,join((file,current.camera.id,next.camera.id,ep,info.raw...,info.desired...,info.recommended...,info.previous_actual,request...,next.applied...,"learner",hash),","));println(predictions,join((ep,step,current.camera.id,hash,shadow.input_sha256,shadow.steer,shadow.drive,ms),","));flush(frames);flush(controls);flush(predictions)
                current=next;steps=step;samples+=1
            end
            push!(results,Dict("episode"=>ep,"case"=>id,"seed"=>plan["seeds"][ep],"ready"=>prepared.ready,"preparation_ticks"=>prepared.ticks,"steps"=>steps,"terminal"=>current.terminal,"success"=>current.terminal==1,"collisions"=>current.camera.collisions,"lane_invasions"=>current.camera.lane_invasions,"final_cte"=>current.signed_cte,"final_heading"=>current.signed_heading,"route_progress"=>current.s,"recovery_time"=>current.recovery_time))
            metadata=Dict("format"=>1,"backend"=>"carla","version"=>"0.9.16","split"=>"train","map"=>"Town01","width"=>64,"height"=>40,"samples"=>samples,"scenario_ids"=>plan["case_ids"],"episode_commands"=>fill(2,length(plan["case_ids"])),"episode_initial_steering"=>initial_steering,"control_contract"=>"dual-target-v1","label_semantics"=>"current learner RGB -> privileged static desired teacher;actual learner controls separately recorded,no teacher correction","results"=>results)
            open(joinpath(output,"dataset.toml"),"w") do io;TOML.print(io,metadata);end;println(results[end]);flush(stdout)
         end
        end
       end
      end
    finally
        close_carla!(session)
    end
    fit_parameter_hash(model)==before||error("frozen learner generator changed")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&center_dagger_main()
