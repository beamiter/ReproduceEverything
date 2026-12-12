#!/usr/bin/env julia
using Flux,Random,Serialization,TOML
include("load_runtime.jl")
using .JuliaFunE2E

function carla_option(args,key,default)
    i=findfirst(==(key),args)
    i===nothing && return default
    i<length(args) || error("$key requires a value")
    args[i+1]
end

carla_toml(x::NamedTuple)=Dict(string(k)=>(v isa NamedTuple ? carla_toml(v) : string(v) in ("missing",) ? "not_measured" : v isa Symbol ? string(v) : v)
                               for (k,v) in pairs(x))

function carla_main(args=ARGS)
    if "--help" in args
        println("Preflight: julia --project=e2e e2e/run_carla.jl --mode preflight --client-path ../carla-client")
        println("Collect: ... --mode collect --exclusive --map Town01 --split train --spawns 0,1,2,3 --output e2e/artifacts/carla-data")
        println("Train: ... --mode train --data e2e/artifacts/carla-data --output e2e/artifacts/carla-model")
        println("Infer + ablations: ... --exclusive --map Town01 --checkpoint e2e/artifacts/carla-model/policy.jls --spawns 10,11,12,13")
        return
    end
    exclusive="--exclusive" in args
    args=filter(!=("--exclusive"),args)
    allowed=Set(["--mode","--python","--client-path","--host","--port","--timeout","--map","--split","--spawns","--steps","--rounds","--epochs","--flip-augment","--seed","--lateral-jitter","--yaw-jitter","--image-modes","--data","--checkpoint","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid options; use --help")
    mode=carla_option(args,"--mode","infer")
    python=carla_option(args,"--python","python3")
    client_path=carla_option(args,"--client-path",nothing)
    host=carla_option(args,"--host","127.0.0.1")
    port=parse(Int,carla_option(args,"--port","2000"))
    timeout=parse(Float64,carla_option(args,"--timeout","5"))
    mapname=carla_option(args,"--map","")
    if mode=="preflight"
        cmd=`$python $(joinpath(@__DIR__,"carla","sidecar.py")) --preflight --host $host --port $port --timeout $timeout`
        client_path!==nothing && (cmd=addenv(cmd,"PYTHONPATH"=>abspath(client_path)))
        # Avoid ProcessFailedException rendering the complete inherited env.
        process=run(ignorestatus(cmd))
        success(process) || error("CARLA preflight failed: official client could not verify $host:$port; see Python stderr")
        return
    end
    output=abspath(carla_option(args,"--output",joinpath(@__DIR__,"artifacts","carla-$mode")))
    if mode=="train"
        path=carla_option(args,"--data",nothing)
        path===nothing && error("--data is required for real CARLA training")
        data=load_carla_dataset(path)
        Random.seed!(14821)
        model=VisualDrivingPolicy()
        flip_augmentation=parse(Bool,carla_option(args,"--flip-augment","false"))
        result=fit_visual_policy!(model,data;epochs=parse(Int,carla_option(args,"--epochs","24")),flip_augmentation)
        mkpath(output)
        serialize(joinpath(output,"policy.jls"),Dict("format"=>1,"backend"=>"carla","model"=>model,
            "data_metadata"=>data.metadata,"losses"=>result.losses,"flip_augmentation"=>flip_augmentation))
        open(joinpath(output,"training.toml"),"w") do io
            TOML.print(io,Dict("backend"=>"carla","samples"=>size(data.images,4),
                "first_loss"=>first(result.losses),"last_loss"=>last(result.losses),
                "first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,
                "cnn_weight_change"=>result.cnn_weight_change,"julia_version"=>string(VERSION),
                "flux_version"=>string(Base.pkgversion(Flux)),
                "flip_augmentation"=>flip_augmentation,
                "initialization_seed"=>14821,"shuffle_seed"=>1234,
                "epochs"=>parse(Int,carla_option(args,"--epochs","24")),"batchsize"=>64,"learning_rate"=>0.001);sorted=true)
        end
        println("Saved CARLA-trained checkpoint: ",joinpath(output,"policy.jls"))
        return
    end
    mode in ("collect","infer") || error("mode must be preflight, collect, train or infer")
    spawns=parse.(Int,split(carla_option(args,"--spawns",mode=="collect" ? "0,1,2,3" : "10,11,12,13"),","))
    steps=parse(Int,carla_option(args,"--steps",mode=="collect" ? "200" : "600"))
    seed=parse(Int,carla_option(args,"--seed",mode=="collect" ? "19001" : "29000"))
    seed>=0 || error("seed must be nonnegative")
    model=nothing
    if mode=="infer"
        image_modes=Symbol.(split(carla_option(args,"--image-modes","normal,black,shuffle,frozen"),","))
        !isempty(image_modes) && length(unique(image_modes))==length(image_modes) &&
            all(m->m in (:normal,:black,:shuffle,:frozen),image_modes) || error("invalid image modes")
        checkpoint=carla_option(args,"--checkpoint",nothing)
        checkpoint===nothing && error("--checkpoint trained on actual CARLA data is required; no toy fallback")
        saved=deserialize(checkpoint) # only load trusted locally created checkpoints
        get(saved,"backend",nothing)=="carla" && get(saved,"format",0)==1 || error("checkpoint is not CARLA-trained")
        isempty(intersect(spawns,saved["data_metadata"]["spawns"])) || error("inference spawn IDs overlap training")
        model=saved["model"]
    end
    lateral_jitter=parse(Float64,carla_option(args,"--lateral-jitter","0"))
    yaw_jitter=parse(Float64,carla_option(args,"--yaw-jitter","0"))
    session=start_carla(;python,client_path,host,port,timeout,exclusive,expected_map=mapname,lateral_jitter,yaw_jitter)
    try
        if mode=="collect"
            splitname=Symbol(carla_option(args,"--split","train"))
            rounds=parse(Int,carla_option(args,"--rounds","1"))
            meta=collect_carla!(session,output;split=splitname,spawns,steps,seed,rounds)
            meta["lateral_jitter_m"]=lateral_jitter
            meta["yaw_jitter_deg"]=yaw_jitter
            open(joinpath(output,"dataset.toml"),"w") do io;TOML.print(io,meta;sorted=true);end
            println("Actual CARLA collection samples: ",meta["samples"])
        else
            mkpath(output)
            metrics=Dict{String,Any}("backend"=>"carla","session_opened"=>true,"dt"=>0.05,
                "criterion"=>"60m speed-integrated odometry without collision/lane-invasion; not route completion",
                "policy_inputs"=>["native RGB","measured speed"],"cases_per_mode"=>length(spawns))
            for ablation in image_modes
                results=Dict{String,Any}[]
                for (i,spawn) in enumerate(spawns)
                    dir=joinpath(output,"$ablation-spawn$spawn")
                    try
                        result=run_carla_episode!(session,model;spawn_index=spawn,seed=seed+i,steps,image_mode=ablation,output=dir)
                        record=carla_toml(result)
                        record["execution_status"]="completed"
                        push!(results,record)
                    catch err
                        push!(results,Dict("spawn_index"=>spawn,"seed"=>seed+i,"success"=>false,
                            "execution_status"=>"runtime_error","error"=>sprint(showerror,err)))
                        metrics[string(ablation)]=Dict("requested_cases"=>length(spawns),"recorded_cases"=>length(results),
                            "not_run_spawns"=>spawns[(i+1):end],"results"=>results)
                        open(joinpath(output,"metrics.toml"),"w") do io;TOML.print(io,metrics;sorted=true);end
                        rethrow()
                    end
                    # Preserve completed and failed cases before optional video encoding.
                    metrics[string(ablation)]=Dict("successes"=>count(r->r["success"],results),
                        "requested_cases"=>length(spawns),"recorded_cases"=>length(results),
                        "not_run_spawns"=>spawns[(i+1):end],
                        "collisions"=>count(r->r["collisions"]>0,results),
                        "lane_invasions"=>count(r->r["lane_invasions"]>0,results),
                        "timeouts"=>count(r->r["timeout"],results),"results"=>results)
                    open(joinpath(output,"metrics.toml"),"w") do io;TOML.print(io,metrics;sorted=true);end
                    ffmpeg=Sys.which("ffmpeg")
                    if ffmpeg!==nothing
                        input=joinpath(dir,"frame%05d.ppm");video=joinpath(dir,"camera.mp4")
                        run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $input -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $video`)
                    end
                end
            end
            println("Actual CARLA metrics/video: ",output)
        end
    finally
        close_carla!(session)
    end
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && carla_main()
