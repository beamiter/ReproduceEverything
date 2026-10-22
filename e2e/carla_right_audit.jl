"Collect-only forensic trace. Teacher/evaluation truth never enters policy observation."
function audit_curve_episode!(session,model,output;case_id,seed,driver::Symbol,maxsteps=160)
    driver in (:teacher,:learner) && 1<=maxsteps<=160 || error("bounded diagnostic driver/steps required")
    isdir(output) && !isempty(readdir(output)) && error("diagnostic output must be empty")
    current=reset_recovery!(session;case_id,seed,mode=:collect);mkpath(output)
    first=current;rows=0
    open(joinpath(output,"trace.csv"),"w") do io
        println(io,"step,source_frame,target_frame,speed,command,source_s,source_cte,source_heading,raw_desired,static_desired,recommended,previous,predicted_steer,predicted_throttle,predicted_brake,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,next_s,next_cte,next_heading,next_speed,terminal,lane_invasions,source_sha256,policy_sha256")
        for step in 1:maxsteps
            info=teacher_information(session)
            obs=route_observation(current)
            predicted=route_policy_control(model,obs)
            request=driver===:teacher ? info.raw : predicted
            next=driver===:teacher ? step_recovery!(session) : rollout_recovery!(session,request)
            next.camera.id==current.camera.id+1 && abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5 || error("diagnostic frame/timestep mismatch")
            info.frame==current.camera.id && abs(info.previous_actual-current.applied[1])<1e-6 || error("diagnostic teacher/ledger mismatch")
            maximum(abs.(collect(next.applied).-collect(limited_contract_control(request,info.previous_actual))))<1e-5 || error("diagnostic submission mismatch")
            hash=_image_hash(obs.image);hash==_image_hash(current.camera.image) || error("policy pixels changed")
            file="frame"*lpad(step,5,'0');_carla_write_rgb(joinpath(output,file*".rgb"),obs.image);write_rgb_ppm(joinpath(output,file*".ppm"),obs.image)
            println(io,join((step,current.camera.id,next.camera.id,obs.speed,obs.command,current.s,current.signed_cte,current.signed_heading,
                info.raw[1],info.desired[1],info.recommended[1],info.previous_actual,predicted...,request...,next.applied...,
                next.s,next.signed_cte,next.signed_heading,next.camera.speed,next.terminal,next.camera.lane_invasions,hash,hash),","))
            rows=step;current=next;current.terminal!=0 && break
        end
    end
    (;case_id,seed,driver,steps=rows,success=current.terminal==1,terminal=current.terminal,horizon=current.terminal==0,
        initial_cte=first.signed_cte,initial_heading=first.signed_heading,route_completion=min(current.s/current.total,1.),
        final_cte=current.signed_cte,final_heading=current.signed_heading,goal_distance=current.goal_distance,
        lane_invasions=current.camera.lane_invasions,collisions=current.camera.collisions)
end
