using TOML

function _carla_write_rgb(path,image)
    write(path,vec(round.(UInt8,255f0.*permutedims(image,(3,1,2)))))
end

"""Real CARLA teacher collection, aligned as image[t] -> applied control[t+1]."""
function collect_carla!(session::CarlaSession,output;split::Symbol=:train,spawns=[0,1,2,3],
                        seed::Int=19001,steps::Int=200,rounds::Int=1)
    split in (:train,:validation,:test) || throw(ArgumentError("unknown split"))
    steps>0 && rounds>0 && !isempty(spawns) && length(unique(spawns))==length(spawns) || throw(ArgumentError("invalid collection cases"))
    isdir(output) && !isempty(readdir(output)) && throw(ArgumentError("collection output must be empty"))
    mkpath(output)
    samples=0; failures=0; shape=nothing
    open(joinpath(output,"frames.csv"),"w") do io
        println(io,"file,speed,steer,throttle,brake,source_frame,target_frame,episode")
        for (episode,spawn) in enumerate(repeat(collect(spawns),rounds))
            previous=reset_carla!(session;seed=seed+episode,spawn_index=spawn,mode=:collect)
            shape=size(previous.image)
            for step in 1:steps
                next=step_carla!(session)
                # Supervision for the action that advanced previous -> next.
                file="episode$(episode)-frame$(previous.id).rgb"
                _carla_write_rgb(joinpath(output,file),previous.image)
                println(io,join((file,previous.speed,next.teacher...,previous.id,next.id,episode),","))
                samples+=1
                previous=next
                if next.collisions>0 || next.lane_invasions>0
                    failures+=1;break
                end
            end
        end
    end
    metadata=Dict("format"=>1,"backend"=>"carla","version"=>"0.9.16","split"=>string(split),
        "width"=>shape[1],"height"=>shape[2],"samples"=>samples,"seed"=>seed,"spawns"=>collect(spawns),
        "rounds"=>rounds,"episodes"=>rounds*length(spawns),
        "episode_failures"=>failures,"label_alignment"=>"source_frame image/speed -> control applied during target_frame transition",
        "teacher"=>"training-only waypoint pure-pursuit and speed controller; no Traffic Manager listener")
    open(joinpath(output,"dataset.toml"),"w") do io;TOML.print(io,metadata;sorted=true);end
    metadata
end

function load_carla_dataset(path)
    root=abspath(path)
    meta=TOML.parsefile(joinpath(root,"dataset.toml"))
    meta["backend"]=="carla" && meta["format"]==1 && meta["version"]=="0.9.16" || throw(ArgumentError("unsupported dataset"))
    split=Symbol(meta["split"])
    split in (:train,:validation) || throw(ArgumentError("held-out test data cannot be loaded for training"))
    W,H=meta["width"],meta["height"]
    (W,H)==(64,40) || throw(DimensionMismatch("current CNN requires native 64×40 RGB"))
    lines=readlines(joinpath(root,"frames.csv"))[2:end]
    length(lines)==meta["samples"] && !isempty(lines) || throw(ArgumentError("dataset sample count mismatch"))
    images=Array{Float32}(undef,W,H,3,length(lines))
    speeds=Vector{Float32}(undef,length(lines));labels=Matrix{Float32}(undef,2,length(lines))
    for (i,line) in enumerate(lines)
        fields=Base.split(line,",")
        length(fields)==8 || throw(ArgumentError("invalid dataset row"))
        basename(fields[1])==fields[1] || throw(ArgumentError("image filename must be local"))
        source,target=parse.(Int,fields[6:7])
        target==source+1 || throw(ArgumentError("teacher label is not aligned with the next frame"))
        bytes=read(joinpath(root,fields[1]))
        length(bytes)==W*H*3 || throw(ArgumentError("invalid raw RGB size"))
        images[:,:,:,i]=Float32.(permutedims(reshape(bytes,3,W,H),(2,3,1)))./255f0
        speed,steer,throttle,brake=parse.(Float32,fields[2:5])
        all(isfinite,(speed,steer,throttle,brake)) && 0<=speed<=15 && abs(steer)<=1 &&
            0<=throttle<=1 && 0<=brake<=1 || throw(ArgumentError("invalid dataset measurements"))
        speeds[i]=speed;labels[:,i]=Float32[steer,throttle-brake]
    end
    (;images,speeds,labels,split,scenario_ids=haskey(meta,"scenario_ids") ? meta["scenario_ids"] : ["$(meta["split"])-spawn-$s" for s in meta["spawns"]],metadata=meta)
end

"""CARLA evaluation; distance is speed-integrated odometry, not route completion."""
function run_carla_episode!(session,model;spawn_index=10,seed=29001,steps=600,dt=.05,
                            target_distance=60.,image_mode::Symbol=:normal,output=nothing)
    image_mode in (:normal,:black,:shuffle,:frozen) || throw(ArgumentError("unknown ablation"))
    steps>0 && dt>0 && target_distance>0 || throw(ArgumentError("invalid evaluation contract"))
    initial=reset_carla!(session;seed,spawn_index,mode=:infer)
    frozen=copy(initial.image);current=initial
    rng=MersenneTwister(seed)
    latencies=Float64[];distance=0.;terminal=:timeout;count_steps=0
    if output!==nothing
        mkpath(output)
    end
    for step in 1:steps
        pixels=if image_mode===:black
            zeros(Float32,size(current.image))
        elseif image_mode===:frozen
            frozen
        elseif image_mode===:shuffle
            colors=reshape(current.image,:,3)
            reshape(colors[randperm(rng,size(colors,1)),:],size(current.image))
        else
            current.image
        end
        obs=visual_observation(pixels,current.speed)
        output!==nothing && write_rgb_ppm(joinpath(output,"frame"*lpad(step,5,'0')*".ppm"),pixels)
        started=time_ns();control=carla_policy_control(model,obs)
        push!(latencies,(time_ns()-started)/1e6)
        next=step_carla!(session,control)
        # The observed frame timestamps, not wall time or a hidden policy clock.
        delta=next.timestamp-current.timestamp
        abs(delta-dt)<1e-5 || throw(ArgumentError("CARLA timestep changed"))
        distance+=0.5*(current.speed+next.speed)*delta
        current=next;count_steps=step
        if current.collisions>0; terminal=:collision;break;end
        if current.lane_invasions>0;terminal=:lane_invasion;break;end
        if distance>=target_distance;terminal=:distance_success;break;end
    end
    (;seed,spawn_index,image_mode,steps=count_steps,distance_estimate=distance,
      success=terminal===:distance_success,terminal,collisions=current.collisions,
      lane_invasions=current.lane_invasions,timeout=terminal===:timeout,latency=_offline_latency(latencies),
      criterion="distance survival without collision/lane-invasion; not navigation route completion")
end
