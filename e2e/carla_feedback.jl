"Driver identity is a fixed diagnostic schedule, never a policy input."
function feedback_driver(mode::Symbol,step::Int)
    step>0 || error("positive feedback step required")
    mode===:teacher_shadow && return :teacher
    mode===:action_replay && return :recorded
    mode===:teacher_pulse && return step<=30 ? :recorded : step<=50 ? :teacher : :policy
    mode in (:normal,:black,:frozen,:shuffle) && return :policy
    mode in (:speed_only,:fixed) && return mode
    error("unknown feedback diagnostic mode")
end

function feedback_episode!(session,model::VisualDrivingPolicy,output;case_id,seed,mode::Symbol,reference=NTuple{3,Float32}[])
    feedback_driver(mode,1)
    isdir(output) && !isempty(readdir(output)) && error("feedback output must be empty")
    mode in (:action_replay,:teacher_pulse) && isempty(reference) && error("recorded normal reference required")
    current=reset_recovery!(session;case_id,seed,mode=:collect);first=current;mkpath(output)
    frozen=copy(current.camera.image);rng=MersenneTwister(seed);steps=0;teacher_steps=0;recorded_steps=0;reference_exhausted=false
    errors=Float64[current.signed_cte];headings=Float64[current.signed_heading];rates=Float64[];latencies=Float64[];previous=0.
    requests=NTuple{3,Float32}[]
    open(joinpath(output,"trace.csv"),"w") do io
        println(io,"step,driver,source_frame,target_frame,source_time,target_time,speed,command,source_s,source_cte,source_heading,raw_network_steer,raw_network_drive,policy_steer,policy_throttle,policy_brake,teacher_raw_steer,teacher_raw_throttle,teacher_raw_brake,teacher_desired,teacher_recommended,previous,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,next_s,next_cte,next_heading,next_speed,recovery_time,goal_distance,terminal,collisions,lane_invasions,source_sha256,policy_sha256")
        for step in 1:240
            driver=feedback_driver(mode,step)
            if driver===:recorded && step>length(reference);reference_exhausted=true;break;end
            info=teacher_information(session)
            pixels=intervene_image(current.camera.image,mode in (:black,:frozen,:shuffle) ? mode : :normal,frozen,rng)
            obs=route_observation(pixels,current.camera.speed,current.command)
            started=time_ns();policy=route_policy_control(model,obs);push!(latencies,(time_ns()-started)/1e6)
            command=zeros(Float32,3,1);command[obs.command]=1
            raw=visual_actions(model,reshape(pixels,64,40,3,1),Float32[obs.speed],command)[:,1]
            expected=(clamp(raw[1],-.7f0,.7f0),clamp(raw[2],0f0,.6f0),clamp(-raw[2],0f0,1f0))
            expected==policy || error("raw/policy actuator conversion mismatch")
            request=driver===:teacher ? info.raw : driver===:recorded ? reference[step] : driver===:fixed ? (0f0,.2f0,0f0) : driver===:speed_only ?
                (0f0,clamp(.7f0*(3f0-obs.speed),0f0,.6f0),clamp(.7f0*(obs.speed-3f0),0f0,1f0)) : policy
            next=driver===:teacher ? step_recovery!(session) : rollout_recovery!(session,request)
            next.camera.id==current.camera.id+1 && info.frame==current.camera.id && abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5 || error("feedback frame/timestep alignment")
            abs(info.previous_actual-current.applied[1])<1e-6 || error("feedback previous control mismatch")
            maximum(abs.(collect(next.applied).-collect(limited_contract_control(request,info.previous_actual))))<1e-5 || error("feedback request/submission mismatch")
            file="frame"*lpad(step,5,'0');_carla_write_rgb(joinpath(output,"source"*lpad(step,5,'0')*".rgb"),current.camera.image);write_rgb_ppm(joinpath(output,file*".ppm"),pixels)
            println(io,join((step,driver,current.camera.id,next.camera.id,current.camera.timestamp,next.camera.timestamp,obs.speed,obs.command,current.s,current.signed_cte,current.signed_heading,
                raw...,policy...,info.raw...,info.desired[1],info.recommended[1],info.previous_actual,request...,next.applied...,
                next.s,next.signed_cte,next.signed_heading,next.camera.speed,next.recovery_time,next.goal_distance,next.terminal,next.camera.collisions,next.camera.lane_invasions,_image_hash(current.camera.image),_image_hash(pixels)),","))
            push!(requests,Tuple(Float32.(request)));teacher_steps+=driver===:teacher;recorded_steps+=driver===:recorded
            push!(errors,next.signed_cte);push!(headings,next.signed_heading);push!(rates,(next.applied[1]-previous)/.05);previous=next.applied[1]
            current=next;steps=step;current.terminal!=0 && break
        end
    end
    assisted=mode in (:teacher_shadow,:teacher_pulse,:action_replay)
    result=(;case_id,seed,mode,steps,success=current.terminal==1,assisted,teacher_steps,recorded_steps,reference_exhausted,
        pure_visual=mode in (:normal,:black,:frozen,:shuffle),terminal=current.terminal,initial_cte=first.signed_cte,initial_heading=first.signed_heading,
        route_completion=min(current.s/current.total,1.),goal_distance=current.goal_distance,final_cte=current.signed_cte,final_heading=current.signed_heading,
        rms_cte=sqrt(mean(abs2,errors)),max_cte=maximum(abs,errors),rms_heading=sqrt(mean(abs2,headings)),max_heading=maximum(abs,headings),
        recovery_time=current.recovery_time,collisions=current.camera.collisions,lane_invasions=current.camera.lane_invasions,
        rms_steer_rate=isempty(rates) ? 0. : sqrt(mean(abs2,rates)),max_steer_rate=isempty(rates) ? 0. : maximum(abs,rates),latency=_offline_latency(latencies))
    (;result,requests)
end
