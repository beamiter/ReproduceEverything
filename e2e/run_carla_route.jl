#!/usr/bin/env julia
include("run_carla.jl")
using SHA
function route_main(args=ARGS)
    if "--help" in args
        println("Use python3 e2e/carla/route_experiment.py --client-path ../carla-client --output ../carla-route-evidence/experiment; see docs/CARLA_ROUTE_STAGE.md")
        return
    end
    allowed=Set(["--action","--catalog","--map","--client-path","--port","--output","--checkpoint","--data","--epochs","--rounds","--modes","--cases","--seed-base"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid route options")
    option(key,default)=carla_option(args,key,default)
    action=option("--action","oracle");root=abspath(option("--output","e2e/artifacts/route"));mkpath(root)
    if action=="train"
        data=load_route_dataset(option("--data",""));Random.seed!(14821)
        model=VisualDrivingPolicy(;navigation=true)
        epochs=parse(Int,option("--epochs","24"));1<=epochs<=24 || error("24 epoch budget")
        size(data.images,4)<=6000 || error("6000 frame budget")
        result=fit_visual_policy!(model,data;epochs,flip_augmentation=true)
        serialize(joinpath(root,"policy.jls"),Dict("format"=>1,"backend"=>"carla-route","model"=>model,"data_metadata"=>data.metadata))
        open(joinpath(root,"training.toml"),"w") do io
            TOML.print(io,Dict("samples"=>size(data.images,4),"losses"=>result.losses,
                "first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,"cnn_weight_change"=>result.cnn_weight_change,
                "epochs"=>epochs,"seed"=>14821,"shuffle_seed"=>1234,"map"=>"Town01",
                "flux_version"=>string(Base.pkgversion(Flux)),"julia_version"=>string(VERSION));sorted=true)
        end
        println("route CNN training complete");return
    end
    mapname=option("--map","Town01");seedbase=parse(Int,option("--seed-base",mapname=="Town01" ? "41000" : "51000"));catalog=option("--catalog","");client=option("--client-path",nothing)
    case_ids=split(option("--cases","fork_left,fork_right,clear_straight,blocked_stop"),",")
    # Scenario catalog generator guarantees these names on the installed maps.
    model=nothing
    if action=="evaluate"
        saved=deserialize(option("--checkpoint",""));saved["backend"]=="carla-route" || error("wrong checkpoint backend")
        saved["data_metadata"]["map"]!=mapname || error("evaluation map overlaps training")
        model=saved["model"]
    end
    session=start_route_carla(catalog;client_path=client,port=parse(Int,option("--port","25200")),timeout=25,
        exclusive=true,expected_map=mapname,lateral_jitter=.15,yaw_jitter=2.)
    results=Dict{String,Any}[]
    try
        if action=="collect"
            splitname=mapname=="Town01" ? :train : :validation
            collect_route!(session,root;split=splitname,mapname,case_ids,seed=seedbase,rounds=parse(Int,option("--rounds","2")))
            return
        end
        action in ("oracle","evaluate") || error("unknown action")
        modes=action=="oracle" ? ["teacher"] : split(option("--modes","normal,black,frozen,shuffle,speed_only,fixed"),",")
        for mode in modes,(i,id) in enumerate(case_ids)
            baseline=mode in ("teacher","speed_only","fixed") ? Symbol(mode) : :policy
            image_mode=baseline===:policy ? Symbol(mode) : :normal
            seed=seedbase+(id=="blocked_stop" ? 3 : i)
            dir=joinpath(root,"$mode-$id")
            try
                result=run_route_episode!(session,model;case_id=id,seed,baseline,image_mode,output=dir)
                record=carla_toml(result);record["status"]="completed";push!(results,record)
            catch err
                push!(results,Dict("case_id"=>id,"mode"=>mode,"seed"=>seed,"status"=>"runtime_error","success"=>false,"error"=>sprint(showerror,err)))
                rethrow()
            finally
                open(joinpath(root,"metrics.toml"),"w") do io
                    TOML.print(io,Dict("map"=>mapname,"results"=>results,"requested"=>length(modes)*length(case_ids),
                        "completed"=>length(results),"successes"=>count(r->r["success"],results),"catalog_sha256"=>bytes2hex(sha256(read(catalog))));sorted=true)
                end
            end
            ffmpeg=Sys.which("ffmpeg")
            if ffmpeg!==nothing
                run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $(joinpath(dir,"frame%05d.ppm")) -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $(joinpath(dir,"camera.mp4"))`)
            end
            println("$mapname $mode $id: ",results[end]);flush(stdout)
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && route_main()
