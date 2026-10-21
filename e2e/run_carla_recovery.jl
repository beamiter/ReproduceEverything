#!/usr/bin/env julia
include("run_carla.jl")
function recovery_main(args=ARGS)
    if "--help" in args
        println("python3 e2e/carla/recovery_experiment.py --client-path ../carla-client --output ../carla-recovery-evidence/run");return
    end
    allowed=Set(["--action","--output","--data","--checkpoint","--epochs","--cases","--seed-base","--catalog","--client-path","--port","--modes"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid recovery options")
    option(k,d)=carla_option(args,k,d)
    action=option("--action","evaluate")
    action in ("train","evaluate","collect","dagger") || error("unknown recovery action")
    action=="dagger" && isempty(option("--checkpoint","")) && error("DAgger requires --checkpoint; teacher-only fallback prohibited")
    action=="evaluate" && option("--modes","normal")!="teacher" && isempty(option("--checkpoint","")) && error("evaluation requires --checkpoint")
    output=abspath(option("--output","e2e/artifacts/recovery"))
    if action=="train"
        paths=split(option("--data",""),",");data=balanced_recovery_data(paths)
        checkpoint=option("--checkpoint","");Random.seed!(6317)
        model=isempty(checkpoint) ? VisualDrivingPolicy(;navigation=true) : deserialize(checkpoint)["model"]
        epochs=parse(Int,option("--epochs","24"));1<=epochs<=24 || error("bounded epochs")
        result=fit_visual_policy!(model,data;epochs,lr=isempty(checkpoint) ? .001 : .0005,flip_augmentation=false)
        mkpath(output);serialize(joinpath(output,"policy.jls"),Dict("backend"=>"carla-recovery","format"=>1,"model"=>model))
        open(joinpath(output,"training.toml"),"w") do io
            TOML.print(io,Dict("unique_samples"=>data.unique_samples,"balanced_samples"=>data.balanced_samples,"steer_bins"=>data.bins,
                "losses"=>result.losses,"first_cnn_gradient_norm"=>result.first_cnn_gradient_norm,"cnn_weight_change"=>result.cnn_weight_change,
                "epochs"=>epochs,"flip_augmentation"=>false,"seed"=>6317,"resume"=>!isempty(checkpoint));sorted=true)
        end
        return
    end
    cases=split(option("--cases","center"),",");seedbase=parse(Int,option("--seed-base","110000"))
    checkpoint=option("--checkpoint","");model=isempty(checkpoint) ? nothing : deserialize(checkpoint)["model"]
    session=start_recovery(option("--catalog","");client_path=option("--client-path",nothing),port=parse(Int,option("--port","25200")),
        timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.)
    try
        if action in ("collect","dagger")
            collect_recovery!(session,output;case_ids=cases,seedbase,dagger_model=action=="dagger" ? model : nothing,maxsteps=action=="dagger" ? 100 : 600)
            return
        end
        mkpath(output);results=Dict{String,Any}[];modes=split(option("--modes","normal"),",")
        for mode in modes,(i,id) in enumerate(cases)
            dir=joinpath(output,"$mode-$id")
            try
                result=run_recovery!(session,model;case_id=id,seed=seedbase+i,mode=Symbol(mode),output=dir)
                record=carla_toml(result);record["execution_status"]="completed";push!(results,record)
            catch err
                push!(results,Dict("case_id"=>id,"mode"=>mode,"success"=>false,"recovered"=>false,"terminal"=>"runtime_error","error"=>sprint(showerror,err)));rethrow()
            finally
                open(joinpath(output,"metrics.toml"),"w") do io
                    TOML.print(io,Dict("results"=>results,"requested"=>length(cases)*length(modes),"completed"=>length(results),
                        "successes"=>count(r->r["success"],results),"recoveries"=>count(r->r["recovered"],results));sorted=true)
                end
            end
            ffmpeg=Sys.which("ffmpeg")
            if ffmpeg!==nothing
                run(`$ffmpeg -hide_banner -loglevel error -y -framerate 20 -i $(joinpath(dir,"frame%05d.ppm")) -vf scale=640:400:flags=neighbor -c:v libx264 -pix_fmt yuv420p $(joinpath(dir,"camera.mp4"))`)
            end
            println(mode," ",id,": ",results[end]);flush(stdout)
        end
    finally
        close_carla!(session)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && recovery_main()
