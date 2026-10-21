# Geometry is evaluated in Python. Only these three fields cross into the model.
using SHA
struct RouteObservation{A<:AbstractArray}
    image::A
    speed::Float32
    command::Int
end
function route_observation(image,speed,command)
    v=visual_observation(image,speed)
    command in 1:3 || throw(ArgumentError("navigation must be 1=left,2=straight,3=right"))
    RouteObservation(v.image,v.speed,Int(command))
end
function route_policy_control(model::VisualDrivingPolicy,obs::RouteObservation)
    route_observation(obs.image,obs.speed,obs.command)
    command=zeros(Float32,3,1);command[obs.command]=1
    # The tensor hashed by the runner is this exact image; no normalization,
    # unshuffle, map, route progress, teacher control or hidden clock is used.
    raw=visual_actions(model,reshape(obs.image,size(obs.image)...,1),Float32[obs.speed],command)
    steer,signed=raw[:,1]
    (clamp(steer,-.7f0,.7f0),clamp(signed,0f0,.6f0),clamp(-signed,0f0,1f0))
end
struct RouteFrame
    camera::CarlaFrame
    command::Int
    s::Float64
    total::Float64
    goal_distance::Float64
    heading_error::Float64
    cte::Float64
    clearance::Float64
    terminal::Int
end
function _route_response(session,frame)
    _carla_bounded_read(session.io,session.timeout) do
        fields=split(readline(session.io))
        length(fields)==9 && fields[1]=="ROUTE" || throw(ArgumentError("invalid route metadata"))
        command=parse(Int,fields[2]);values=parse.(Float64,fields[3:8]);terminal=parse(Int,fields[9])
        command in 1:3 && terminal in 0:4 && all(isfinite,values) && all(>=(0),values[[1,2,3,4,5]]) ||
            throw(ArgumentError("invalid route measurements"))
        RouteFrame(frame,command,values...,terminal)
    end
end
function start_route_carla(catalog;kwargs...)
    start_carla(;sidecar_path=joinpath(@__DIR__,"carla","route_sidecar.py"),
        sidecar_args=["--catalog",abspath(catalog)],protocol="JFROUTE1",kwargs...)
end
function reset_route!(session;seed,case_id,mode=:infer)
    mode in (:infer,:collect) && seed>=0 && occursin(r"^[a-z_]+$",case_id) || throw(ArgumentError("invalid route reset"))
    session.closed && throw(ArgumentError("closed session"))
    session.previous_frame,session.previous_time=-1,-Inf;session.mode=mode
    println(session.io,"ROUTE_RESET $seed $case_id $mode");flush(session.io)
    _route_response(session,_carla_response!(session))
end
step_route!(session,control=nothing)=_route_response(session,step_carla!(session,control))
route_observation(f::RouteFrame)=route_observation(f.camera.image,f.camera.speed,f.command)

function intervene_image(image,mode,frozen,rng)
    mode===:normal && return image
    mode===:black && return zeros(Float32,size(image))
    mode===:frozen && return frozen
    if mode===:shuffle
        colors=reshape(image,:,3)
        return reshape(colors[randperm(rng,size(colors,1)),:],size(image))
    end
    throw(ArgumentError("unknown visual intervention"))
end
_image_hash(image)=bytes2hex(sha256(reinterpret(UInt8,vec(image))))

"Run one actual route episode. Odometry never decides success."
function run_route_episode!(session,model;case_id,seed,steps=600,image_mode=:normal,baseline=:policy,output=nothing,save_frames=true)
    baseline in (:policy,:speed_only,:fixed,:teacher) || throw(ArgumentError("unknown baseline"))
    image_mode in (:normal,:black,:shuffle,:frozen) || throw(ArgumentError("unknown intervention"))
    current=reset_route!(session;seed,case_id,mode=baseline===:teacher ? :collect : :infer)
    frozen=copy(current.camera.image);rng=MersenneTwister(seed)
    latencies=Float64[];odometry=0.;max_cte=0.;stepcount=0;maxsteerrate=0.;maxaccel=0.;laststeer=0.
    terminal=0;pixel_changes=0;unique_inputs=Set{String}()
    trace=output===nothing ? devnull : (mkpath(output);open(joinpath(output,"trace.csv"),"w"))
    println(trace,"step,source_frame,target_frame,command,speed,steer,throttle,brake,route_s,goal_distance,cte,terminal,source_sha256,policy_tensor_sha256")
    try
        for step in 1:steps
            camera=current.camera
            pixels=intervene_image(camera.image,image_mode,frozen,rng)
            obs=route_observation(pixels,camera.speed,current.command)
            sourcehash=_image_hash(camera.image);inputhash=_image_hash(obs.image)
            pixel_changes+=sourcehash!=inputhash;push!(unique_inputs,inputhash)
            output!==nothing && save_frames && write_rgb_ppm(joinpath(output,"frame"*lpad(step,5,'0')*".ppm"),pixels)
            started=time_ns()
            control=baseline===:teacher ? nothing : baseline===:fixed ? (0f0,.2f0,0f0) : baseline===:speed_only ?
                (0f0,clamp(.7f0*(3f0-camera.speed),0f0,.6f0),clamp(.7f0*(camera.speed-3f0),0f0,1f0)) : route_policy_control(model,obs)
            push!(latencies,(time_ns()-started)/1e6)
            next=step_route!(session,control)
            dt=next.camera.timestamp-camera.timestamp
            abs(dt-.05)<1e-5 || error("fixed time step changed")
            applied=control===nothing ? next.camera.teacher : control
            odometry+=(camera.speed+next.camera.speed)*.5dt
            maxaccel=max(maxaccel,abs(next.camera.speed-camera.speed)/dt)
            maxsteerrate=max(maxsteerrate,abs(applied[1]-laststeer)/dt);laststeer=applied[1]
            max_cte=max(max_cte,next.cte)
            println(trace,join((step,camera.id,next.camera.id,obs.command,camera.speed,applied...,next.s,next.goal_distance,next.cte,next.terminal,sourcehash,inputhash),","))
            current=next;terminal=next.terminal;stepcount=step
            terminal!=0 && break
        end
    finally
        trace!==devnull && close(trace)
    end
    names=(:timeout,:route_success,:collision_or_clearance,:corridor_exit,:route_reversal_or_jump)
    (;case_id,seed,baseline,image_mode,steps=stepcount,success=terminal==1,terminal=names[terminal+1],
        route_progress=current.s,route_total=current.total,route_completion=min(current.s/current.total,1.),
        goal_distance=current.goal_distance,heading_error=current.heading_error,max_cte,
        distance_estimate=odometry,collisions=current.camera.collisions,lane_invasions=current.camera.lane_invasions,
        timeout=terminal==0,max_acceleration=maxaccel,max_steer_rate=maxsteerrate,
        changed_input_frames=pixel_changes,unique_policy_images=length(unique_inputs),latency=_offline_latency(latencies))
end

function collect_route!(session,output;split=:train,mapname,case_ids,seed=41000,rounds=1,steps=600)
    split in (:train,:validation) || throw(ArgumentError("test images/labels cannot be training data"))
    mapname==(split===:train ? "Town01" : "Town02") || throw(ArgumentError("map split contract violated"))
    isdir(output) && !isempty(readdir(output)) && throw(ArgumentError("output must be empty"))
    mkpath(output);commands=Int[];results=Dict{String,Any}[];samples=0
    open(joinpath(output,"frames.csv"),"w") do io
        println(io,"file,speed,steer,throttle,brake,source_frame,target_frame,episode")
        for (episode,id) in enumerate(repeat(case_ids,rounds))
            case_index=findfirst(==(id),case_ids)
            episode_seed=seed+100*div(episode-1,length(case_ids))+(id=="blocked_stop" ? 3 : case_index)
            current=reset_route!(session;seed=episode_seed,case_id=id,mode=:collect)
            push!(commands,current.command)
            for step in 1:steps
                next=step_route!(session)
                file="episode$episode-frame$(current.camera.id).rgb"
                _carla_write_rgb(joinpath(output,file),current.camera.image)
                println(io,join((file,current.camera.speed,next.camera.teacher...,current.camera.id,next.camera.id,episode),","))
                samples+=1;current=next
                current.terminal!=0 && break
            end
            push!(results,Dict("case"=>id,"seed"=>episode_seed,"terminal"=>current.terminal,"route_s"=>current.s,"goal_distance"=>current.goal_distance))
        end
    end
    meta=Dict("format"=>1,"backend"=>"carla","version"=>"0.9.16","split"=>string(split),"map"=>mapname,
        "width"=>64,"height"=>40,"samples"=>samples,"scenario_ids"=>["$mapname/$id" for id in repeat(case_ids,rounds)],"episode_commands"=>commands,
        "case_ids"=>case_ids,"seed_base"=>seed,"lateral_jitter_m"=>.15,"yaw_jitter_deg"=>2.,"rounds"=>rounds,"episodes"=>length(commands),"results"=>results)
    open(joinpath(output,"dataset.toml"),"w") do io;TOML.print(io,meta;sorted=true);end
    meta
end
function load_route_dataset(path)
    d=load_carla_dataset(path)
    get(d.metadata,"map","")==(d.split===:train ? "Town01" : "Town02") || throw(ArgumentError("map split contract violated"))
    lines=readlines(joinpath(path,"frames.csv"))[2:end];commands=zeros(Float32,3,length(lines))
    for (i,line) in enumerate(lines)
        episode=parse(Int,split(line,",")[8]);c=d.metadata["episode_commands"][episode]
        c in 1:3 || throw(ArgumentError("invalid command"));commands[c,i]=1
    end
    merge(d,(;commands))
end
