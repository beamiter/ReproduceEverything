# Teacher/controller audit data stays separate from the RGB/speed/intent boundary.
function static_contract_control(values)
    length(values)==3 && all(isfinite,values) || error("finite desired control required")
    steer,throttle,brake=values
    b=clamp(brake,0.,1.)
    (clamp(steer,-.7,.7),b>0 ? 0. : clamp(throttle,0.,.6),b)
end
function limited_contract_control(values,previous,dt=.05)
    isfinite(previous) && abs(previous)<=.7 && isfinite(dt) && dt>0 || error("invalid actuator history")
    steer,throttle,brake=static_contract_control(values)
    (clamp(steer,previous-1.5dt,previous+1.5dt),throttle,brake)
end

"Collect-only query. Virtual history never changes the actual controller ledger."
function teacher_information(session;previous=nothing)
    session.mode===:collect && !session.closed || error("teacher information prohibited in inference")
    previous===nothing || (isfinite(previous) && abs(previous)<=.7) || error("invalid virtual history")
    println(session.io,previous===nothing ? "LABEL_INFO" : "LABEL_INFO $previous");flush(session.io)
    _carla_bounded_read(session.io,session.timeout) do
        parts=split(readline(session.io))
        length(parts)==17 && parts[1]=="LABELINFO" || error("invalid teacher information reply")
        x=parse.(Float64,parts[2:15]);frame=parse(Int,parts[16]);route_s=parse(Float64,parts[17])
        all(isfinite,x) && isfinite(route_s) && frame==session.previous_frame || error("unaligned teacher information")
        info=(;raw=Tuple(x[1:3]),desired=Tuple(x[4:6]),recommended=Tuple(x[7:9]),previous_used=x[10],previous_actual=x[11],ledger=Tuple(x[12:14]),frame,route_s)
        maximum(abs.(collect(info.desired).-collect(static_contract_control(info.raw))))<1e-6 || error("static desired contract mismatch")
        maximum(abs.(collect(info.recommended).-collect(limited_contract_control(info.raw,info.previous_used))))<1e-6 || error("rate limit contract mismatch")
        abs(info.previous_actual-info.ledger[1])<1e-6 || error("actual controller ledger mismatch")
        info
    end
end

function contract_episode_seeds(case_ids,seedbase,explicit=nothing)
    values=explicit===nothing ? seedbase .+ collect(eachindex(case_ids)) : explicit
    values isa AbstractVector && length(values)==length(case_ids) && all(x->x isa Integer && x>=0,values) || error("one nonnegative integer seed per case required")
    Int.(values)
end
function collect_control_contract!(session,output;case_ids,seedbase,driver=:teacher,model=nothing,maxsteps=100,diagnostic=false,sample_audit=nothing,episode_seeds=nothing)
    driver in (:teacher,:learner,:paired) || error("invalid collection driver")
    driver!==:teacher && model===nothing && error("frozen learner required")
    seeds=contract_episode_seeds(case_ids,seedbase,episode_seeds)
    isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    mkpath(output);results=Dict{String,Any}[];samples=0;episode=0
    drivers=driver===:paired ? (:teacher,:learner) : (driver,)
    open(joinpath(output,"frames.csv"),"w") do frames
      open(joinpath(output,"control.csv"),"w") do controls
       open(joinpath(output,"virtual-history.csv"),"w") do virtual
        println(frames,"file,speed,steer,throttle,brake,source_frame,target_frame,episode")
        println(controls,"file,source_frame,target_frame,episode,driver,raw_steer,raw_throttle,raw_brake,desired_steer,desired_throttle,desired_brake,recommended_steer,recommended_throttle,recommended_brake,previous_actual,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,route_s,cte,heading,source_sha256")
        println(virtual,"episode,case,driver,step,source_frame,source_sha256,previous_used,previous_actual,raw_steer,desired_steer,recommended_steer,query_frame,ledger_steer")
        for (case_index,id) in enumerate(case_ids),who in drivers
            episode+=1;seed=seeds[case_index]
            current=reset_recovery!(session;case_id=id,seed,mode=:collect);initial=current
            steps=0
            for step in 1:maxsteps
                current.terminal!=0 && break
                info=teacher_information(session);hash=_image_hash(current.camera.image)
                abs(info.previous_actual-current.applied[1])<1e-6 || error("previous actual control is not current frame ledger")
                if diagnostic && (step-1)%20==0
                    for previous in (-.3,0.,.3)
                        other=teacher_information(session;previous)
                        other.raw==info.raw && other.desired==info.desired && other.previous_actual==info.previous_actual && other.ledger==info.ledger || error("virtual history mutated desired or actual state")
                        println(virtual,join((episode,id,who,step,current.camera.id,hash,other.previous_used,other.previous_actual,other.raw[1],other.desired[1],other.recommended[1],other.frame,other.ledger[1]),","))
                    end
                    teacher_information(session)==info || error("virtual history changed controller state")
                end
                request=who===:teacher ? info.raw : route_policy_control(model,route_observation(current))
                next=who===:teacher ? step_recovery!(session) : rollout_recovery!(session,request)
                next.camera.id==current.camera.id+1 || error("control contract frame alignment")
                abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5 || error("control contract timestep")
                who===:teacher && maximum(abs.(collect(next.applied).-collect(info.recommended)))>=1e-5 && error("recommended teacher command was not submitted")
                maximum(abs.(collect(next.applied).-collect(limited_contract_control(request,info.previous_actual))))<1e-5 || error("requested/actually submitted command mismatch")
                sample_audit===nothing || sample_audit(current,next,info,request,episode,id,who,step)
                file="episode$episode-frame$(current.camera.id).rgb";_carla_write_rgb(joinpath(output,file),current.camera.image)
                println(frames,join((file,current.camera.speed,info.recommended...,current.camera.id,next.camera.id,episode),","))
                println(controls,join((file,current.camera.id,next.camera.id,episode,who,info.raw...,info.desired...,info.recommended...,info.previous_actual,request...,next.applied...,current.s,current.signed_cte,current.signed_heading,hash),","))
                samples+=1;current=next;steps=step
                current.terminal!=0 && break
            end
            push!(results,Dict("case"=>id,"driver"=>string(who),"seed"=>seed,"steps"=>steps,"terminal"=>current.terminal,"horizon"=>current.terminal==0,
                "route_completion"=>min(current.s/current.total,1.),"goal_distance"=>current.goal_distance,"collisions"=>current.camera.collisions,"lane_invasions"=>current.camera.lane_invasions,
                "initial_cte"=>initial.signed_cte,"initial_heading"=>initial.signed_heading,"initial_speed"=>initial.camera.speed,
                "final_cte"=>current.signed_cte,"final_heading"=>current.signed_heading,"route_s"=>current.s,"recovery_time"=>current.recovery_time,"recovered"=>current.recovery_time>=0))
            open(joinpath(output,"collection-progress.toml"),"w") do io
                TOML.print(io,Dict("completed_episodes"=>length(results),"samples"=>samples,"last_case"=>id,"last_terminal"=>current.terminal);sorted=true)
            end
            println(results[end]);flush(stdout)
        end
       end
      end
    end
    meta=Dict("format"=>1,"backend"=>"carla","version"=>"0.9.16","split"=>diagnostic ? "diagnostic" : "train","map"=>"Town01","width"=>64,"height"=>40,
        "samples"=>samples,"scenario_ids"=>[r["case"] for r in results],"episode_commands"=>fill(2,length(results)),"results"=>results,
        "control_contract"=>"dual-target-v1","label_semantics"=>"frames.csv is current-state bounded teacher recommendation; control.csv separates raw/static desired, previous ledger and actual next command")
    open(joinpath(output,"dataset.toml"),"w") do io;TOML.print(io,meta;sorted=true);end
    meta
end

"Load both target variants from the same trusted TRAIN frames, with full ledger audit."
function load_control_dataset(paths;target=:rate_limited)
    target in (:rate_limited,:desired) || error("invalid supervision target")
    batches=map(paths) do path
        meta=TOML.parsefile(joinpath(path,"dataset.toml"))
        get(meta,"split","")=="train" && get(meta,"control_contract","")=="dual-target-v1" || error("only audited dual-target TRAIN data accepted")
        data=load_route_dataset(path);frame_rows=split.(readlines(joinpath(path,"frames.csv"))[2:end],",")
        lines=split.(readlines(joinpath(path,"control.csv")),",");names=lines[1];rows=[Dict(names.=>x) for x in lines[2:end]]
        length(rows)==size(data.images,4) || error("control record count mismatch")
        initial=get(meta,"episode_initial_steering",zeros(length(meta["episode_commands"])))
        initial isa AbstractVector && length(initial)==length(meta["episode_commands"]) && all(x->x isa Real && isfinite(x) && abs(x)<=.7,initial) || error("invalid declared episode initial control")
        labels=copy(data.labels);ledger=Dict{Int,Float64}();last_target=Dict{Int,Int}()
        for (i,row) in enumerate(rows)
            row["file"]==frame_rows[i][1] && row["source_frame"]==frame_rows[i][6] && row["target_frame"]==frame_rows[i][7] || error("dual-target frame linkage mismatch")
            row["episode"]==frame_rows[i][8] || error("dual-target episode linkage mismatch")
            episode=parse(Int,row["episode"]);source=parse(Int,row["source_frame"])
            !haskey(last_target,episode) || last_target[episode]==source || error("missing or reordered controller history")
            parse(Int,row["target_frame"])==parse(Int,row["source_frame"])+1 || error("dual-target nonconsecutive frame")
            raw=Tuple(parse.(Float64,[row["raw_"*x] for x in ("steer","throttle","brake")]))
            desired=Tuple(parse.(Float64,[row["desired_"*x] for x in ("steer","throttle","brake")]))
            bounded=Tuple(parse.(Float64,[row["recommended_"*x] for x in ("steer","throttle","brake")]))
            previous=parse(Float64,row["previous_actual"])
            abs(previous-get(ledger,episode,initial[episode]))<1e-6 || error("controller ledger chain mismatch or missing reset")
            requested=Tuple(parse.(Float64,[row["requested_"*x] for x in ("steer","throttle","brake")]))
            executed=Tuple(parse.(Float64,[row["executed_"*x] for x in ("steer","throttle","brake")]))
            maximum(abs.(collect(desired).-collect(static_contract_control(raw))))<1e-6 || error("desired target corrupted")
            maximum(abs.(collect(bounded).-collect(limited_contract_control(raw,previous))))<1e-6 || error("bounded target corrupted")
            maximum(abs.(collect(executed).-collect(limited_contract_control(requested,previous))))<1e-5 || error("executed action corrupted")
            row["driver"] in ("teacher","learner") || error("unknown rollout driver")
            row["driver"]=="teacher" && maximum(abs.(collect(executed).-collect(bounded)))>=1e-5 && error("teacher recommendation/execution mismatch")
            row["driver"]=="teacher" && maximum(abs.(collect(requested).-collect(raw)))>=1e-6 && error("teacher raw request mismatch")
            ledger[episode]=executed[1];last_target[episode]=parse(Int,row["target_frame"])
            row["source_sha256"]==_image_hash(data.images[:,:,:,i]) || error("dual-target RGB mismatch")
            maximum(abs.(Float64.(data.labels[:,i]).-[bounded[1],bounded[2]-bounded[3]]))<1e-6 || error("legacy recommendation target mismatch")
            chosen=target===:desired ? desired : bounded
            labels[:,i]=Float32[chosen[1],chosen[2]-chosen[3]]
        end
        merge(data,(;labels))
    end
    n=sum(size(d.images,4) for d in batches);0<n<=9000 || error("native training frame budget exceeded")
    (;images=cat((d.images for d in batches)...;dims=4),speeds=vcat((d.speeds for d in batches)...),labels=hcat((d.labels for d in batches)...),
      commands=hcat((d.commands for d in batches)...),split=:train,unique_samples=n,supervision=target)
end
