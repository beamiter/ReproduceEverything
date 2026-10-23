# Reuses native RGB/speed/intent boundary and the existing full CNN.
struct RecoveryFrame
    camera::CarlaFrame
    command::Int
    s::Float64
    total::Float64
    goal_distance::Float64
    signed_cte::Float64
    signed_heading::Float64
    recovery_time::Float64
    terminal::Int
    applied::NTuple{3,Float32}
end
function _recovery_response(session,camera)
    try
    _carla_bounded_read(session.io,session.timeout) do
        fields=split(readline(session.io))
        length(fields)==12 && fields[1]=="RECOVERY" || error("invalid recovery metadata")
        command=parse(Int,fields[2]);values=parse.(Float64,fields[3:8]);terminal=parse(Int,fields[9]);applied=Tuple(parse.(Float32,fields[10:12]))
        command in 1:3 && terminal in 0:4 && all(isfinite,values) && all(isfinite,applied) || error("invalid recovery measurements")
        RecoveryFrame(camera,command,values...,terminal,applied)
    end
    catch
        # Camera bytes alone are insufficient: malformed/late intent or route
        # metadata must latch the same stop boundary before the caller retries.
        emergency_stop_carla!(session);rethrow()
    end
end
start_recovery(catalog;kwargs...)=start_carla(;sidecar_path=joinpath(@__DIR__,"carla","recovery_sidecar.py"),sidecar_args=["--catalog",abspath(catalog)],protocol="JFRECOVERY1",kwargs...)
function reset_recovery!(session;seed,case_id,mode=:infer)
    mode in (:collect,:infer) && seed>=0 && occursin(r"^[a-z_]+$",case_id) || error("invalid recovery reset")
    session.previous_frame,session.previous_time=-1,-Inf;session.mode=mode
    println(session.io,"RESET_RECOVERY $seed $case_id $mode");flush(session.io)
    _recovery_response(session,_carla_response!(session))
end
step_recovery!(session,control=nothing)=_recovery_response(session,step_carla!(session,control))
function recovery_teacher(session)
    session.mode===:collect || error("teacher queries prohibited in inference")
    println(session.io,"LABEL");flush(session.io)
    _carla_bounded_read(session.io,session.timeout) do
        fields=split(readline(session.io));length(fields)==4 && fields[1]=="LABEL" || error("invalid label reply")
        values=Tuple(parse.(Float32,fields[2:4]));all(isfinite,values) || error("nonfinite teacher");values
    end
end
function rollout_recovery!(session,control)
    session.mode===:collect && length(control)==3 && all(isfinite,control) || error("training-only rollout requires finite control")
    println(session.io,"ROLL ",join(control," "));flush(session.io)
    _recovery_response(session,_carla_response!(session))
end
route_observation(f::RecoveryFrame)=route_observation(f.camera.image,f.camera.speed,f.command)

function run_recovery!(session,model;case_id,seed,steps=600,mode=:normal,output=nothing)
    1<=steps<=600 || throw(ArgumentError("recovery step budget"))
    mode in (:normal,:black,:frozen,:shuffle,:speed_only,:fixed,:teacher) || error("unknown mode")
    current=reset_recovery!(session;case_id,seed,mode=mode===:teacher ? :collect : :infer)
    initial=current;frozen=copy(current.camera.image);rng=MersenneTwister(seed)
    output!==nothing && mkpath(output)
    trace=output===nothing ? devnull : open(joinpath(output,"trace.csv"),"w")
    println(trace,"step,source_frame,target_frame,speed,requested_steer,requested_throttle,requested_brake,applied_steer,applied_throttle,applied_brake,route_s,cte,heading,recovery_time,terminal,source_sha256,policy_sha256,network_sha256")
    latencies=Float64[];errors=Float64[current.signed_cte];headings=Float64[current.signed_heading];rates=Float64[];jerks=Float64[]
    previous_steer=0.;previous_rate=0.;countsteps=0
    try
        for step in 1:steps
            image_mode=mode in (:speed_only,:fixed,:teacher) ? :normal : mode
            pixels=intervene_image(current.camera.image,image_mode,frozen,rng)
            obs=route_observation(pixels,current.camera.speed,current.command)
            output!==nothing && write_rgb_ppm(joinpath(output,"frame"*lpad(step,5,'0')*".ppm"),pixels)
            started=time_ns()
            control=mode===:teacher ? nothing : mode===:fixed ? (0f0,.2f0,0f0) : mode===:speed_only ?
                (0f0,clamp(.7f0*(3f0-obs.speed),0f0,.6f0),clamp(.7f0*(obs.speed-3f0),0f0,1f0)) : route_policy_control(model,obs)
            push!(latencies,(time_ns()-started)/1e6)
            network_hash="unused"
            if mode ∉ (:teacher,:fixed,:speed_only)
                network_pixels=policy_network_image(model,obs.image);network_hash=_image_hash(network_pixels)
                output!==nothing && model isa ContrastNormalizedPolicy && write(joinpath(output,"network"*lpad(step,5,'0')*".f32"),vec(network_pixels))
            end
            next=step_recovery!(session,control);dt=next.camera.timestamp-current.camera.timestamp
            abs(dt-.05)<1e-5 || error("recovery timestep changed")
            rate=(next.applied[1]-previous_steer)/dt;push!(rates,rate);push!(jerks,(rate-previous_rate)/dt)
            previous_steer=next.applied[1];previous_rate=rate
            requested=control===nothing ? next.applied : control
            println(trace,join((step,current.camera.id,next.camera.id,current.camera.speed,requested...,next.applied...,next.s,next.signed_cte,next.signed_heading,next.recovery_time,next.terminal,_image_hash(current.camera.image),_image_hash(obs.image),network_hash),","))
            push!(errors,next.signed_cte);push!(headings,next.signed_heading);current=next;countsteps=step
            current.terminal!=0 && break
        end
    finally
        trace!==devnull && close(trace)
    end
    terminal=(:timeout,:success,:collision,:corridor_or_heading,:reversal_or_jump)[current.terminal+1]
    (;case_id,seed,mode,success=current.terminal==1,terminal,steps=countsteps,
        initial_cte=initial.signed_cte,initial_heading=initial.signed_heading,
        route_progress=current.s,route_completion=min(current.s/current.total,1.),goal_distance=current.goal_distance,
        final_cte=current.signed_cte,final_heading=current.signed_heading,max_cte=maximum(abs,errors),rms_cte=sqrt(mean(abs2,errors)),
        max_heading=maximum(abs,headings),rms_heading=sqrt(mean(abs2,headings)),recovered=current.recovery_time>=0,
        recovery_time=current.recovery_time,collisions=current.camera.collisions,lane_invasions=current.camera.lane_invasions,
        timeout=current.terminal==0,max_applied_steer_rate=maximum(abs,rates),rms_applied_steer_rate=sqrt(mean(abs2,rates)),
        max_applied_steer_acceleration=maximum(abs,jerks),latency=_offline_latency(latencies))
end

function collect_recovery!(session,root;case_ids,seedbase,dagger_model=nothing,maxsteps=600)
    isdir(root) && !isempty(readdir(root)) && error("collection must be empty")
    mkpath(root);results=Dict{String,Any}[];samples=0
    open(joinpath(root,"frames.csv"),"w") do io
        println(io,"file,speed,steer,throttle,brake,source_frame,target_frame,episode")
        for (episode,id) in enumerate(case_ids)
            current=reset_recovery!(session;seed=seedbase+episode,case_id=id,mode=:collect)
            for step in 1:maxsteps
                # Query current-state teacher BEFORE learner action advances it.
                label=recovery_teacher(session)
                next=if dagger_model===nothing
                    step_recovery!(session)
                else
                    control=route_policy_control(dagger_model,route_observation(current))
                    rollout_recovery!(session,control)
                end
                if dagger_model===nothing
                    maximum(abs.(collect(label).-collect(next.applied)))<1e-5 || error("teacher query/submission alignment mismatch")
                end
                file="episode$episode-frame$(current.camera.id).rgb";_carla_write_rgb(joinpath(root,file),current.camera.image)
                println(io,join((file,current.camera.speed,label...,current.camera.id,next.camera.id,episode),","))
                current=next;samples+=1
                current.terminal!=0 && break
            end
            push!(results,Dict("case"=>id,"seed"=>seedbase+episode,"terminal"=>current.terminal,"recovery_time"=>current.recovery_time,"route_s"=>current.s))
        end
    end
    meta=Dict("format"=>1,"backend"=>"carla","version"=>"0.9.16","split"=>"train","map"=>"Town01",
        "width"=>64,"height"=>40,"samples"=>samples,"scenario_ids"=>case_ids,"episode_commands"=>fill(2,length(case_ids)),
        "seed_base"=>seedbase,"results"=>results,"label_semantics"=>dagger_model===nothing ? "current image -> bounded teacher command submitted before next tick" : "current image -> teacher recommendation; next image comes from learner bounded action")
    open(joinpath(root,"dataset.toml"),"w") do io;TOML.print(io,meta;sorted=true);end
    meta
end

"Balance the signed correction labels using only train data; never truth inputs."
function balanced_recovery_data(paths;seed=4801,max_samples=6000,unique_budget=6000)
    ds=load_route_dataset.(paths);images=cat((d.images for d in ds)...;dims=4);speeds=vcat((d.speeds for d in ds)...)
    labels=hcat((d.labels for d in ds)...);commands=hcat((d.commands for d in ds)...)
    n=size(images,4);n<=unique_budget || error("unique training frame budget exceeded")
    bins=[findall(<(-.02f0),labels[1,:]),findall(x->abs(x)<=.02f0,labels[1,:]),findall(>(.02f0),labels[1,:])]
    all(!isempty,bins) || error("both correction signs and center samples are required")
    rng=MersenneTwister(seed);perbin=min(div(max_samples,3),max(256,div(n,3)))
    indices=vcat((rand(rng,bin,perbin) for bin in bins)...);shuffle!(rng,indices)
    (;images=images[:,:,:,indices],speeds=speeds[indices],labels=labels[:,indices],commands=commands[:,indices],split=:train,
      unique_samples=n,bins=length.(bins),balanced_samples=length(indices),metadata=ds[1].metadata)
end
