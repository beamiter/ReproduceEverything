include("run_carla_state_probe.jl")
weather_case_ids_valid(ids)=length(ids)==8&&all(id->occursin(r"^[a-z_]+$",id),ids)
function weather_pair_main(args=ARGS)
    allowed=Set(["--action","--plan","--client-path","--collection","--output"]);iseven(length(args))&&all(args[i] in allowed for i in 1:2:length(args))||error("invalid weatherpair options");option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in ("--action","--plan","--output"))||error("required weatherpair paths")
    plan=TOML.parsefile(option("--plan"));for(p,h) in zip(plan["input_paths"],plan["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(p)))==h||error("frozen weather inputs changed");end
    weather_case_ids_valid(plan["case_ids"])||error("weathercaseIDs must match existing lowercase-alphabetic recovery protocol before server connection");output=abspath(option("--output"));ispath(output)&&error("new output required");mkpath(output);models=[deserialize(p)["model"] for p in plan["model_paths"]];before=fit_parameter_hash.(models);length(models)==3||error("3frozen models")
    if option("--action")=="replay"
        root=option("--collection");rows=_minimal_csv(joinpath(root,"ledger.csv"));saved=_minimal_csv(joinpath(root,"shadows.csv"));n=length(rows);0<n<=160&&length(saved)==3n||error("weather replay count");images=Array{Float32}(undef,64,40,3,n);speed=zeros(Float32,n);command=zeros(Float32,3,n);delta=Float64[]
        for(i,r) in enumerate(rows)
            bytes=read(joinpath(root,"telemetry","episode"*r["episode"],"frame"*lpad(r["source_frame"],8,'0')*".rgb"));image=permutedims(reshape(Float32.(bytes)./255f0,3,64,40),(2,3,1));JuliaFunE2E._image_hash(image)==r["source_sha256"]||error("actualweatherpixelschanged");images[:,:,:,i]=image;speed[i]=parse(Float32,r["speed"]);command[parse(Int,r["command"]),i]=1
            context=vcat(collect(reinterpret(UInt8,vec(image))),collect(reinterpret(UInt8,Float32[speed[i]/8f0])),collect(reinterpret(UInt8,command[:,i])));h=bytes2hex(JuliaFunE2E.sha256(context));all(s->s["policy_input_sha256"]==h,saved[(3i-2):3i])||error("weathercontextchanged")
        end
        for (j,(name,m)) in enumerate(zip(plan["model_names"],models))
            pred=visual_actions(m,images,speed,command);online=reduce(hcat,[parse.(Float32,[saved[3(i-1)+j]["steer"],saved[3(i-1)+j]["drive"]]) for i in 1:n]);difference=Float64(maximum(abs.(pred.-online)));difference<=2e-6||error("weatherreplaymismatch");push!(delta,difference)
            conv=m.encoder[3](m.encoder[2](m.encoder[1](images)));flat=reshape(conv,640,:);dense=m.encoder[5](flat);tanh.(m.head(vcat(dense,reshape(speed,1,:)./8f0,command)))≈pred||error("weatherfeaturepath")
            for(suffix,x) in (("predictions",pred),("conv3",flat),("dense48",dense));open(joinpath(output,name*"-"*suffix*".f32"),"w") do io;write(io,x);end;end
        end
        fit_parameter_hash.(models)==before||error("frozen model changed");open(joinpath(output,"proof.toml"),"w") do io;TOML.print(io,Dict("samples"=>n,"model_names"=>plan["model_names"],"parameters_unchanged"=>true,"all_actual_context_hashes_match"=>true,"maximum_prediction_differences"=>delta,"offline_policy_batches"=>3,"feature_check_batches"=>3,"training"=>0));end;return
    end
    option("--action")=="collect"||error("collect/replay only");length(plan["case_ids"])==8||error("exact8weatherresets");session=start_carla(;client_path=option("--client-path"),port=25200,timeout=25,exclusive=true,expected_map="Town02",lateral_jitter=0.,yaw_jitter=0.,sidecar_path=joinpath(@__DIR__,"carla/weather_pair_sidecar.py"),sidecar_args=["--catalog",plan["catalog"],"--audit-output",joinpath(output,"telemetry")],protocol="JFRECOVERY1");results=Dict{String,Any}[];samples=0
    try
        open(joinpath(output,"ledger.csv"),"w") do ledger
          open(joinpath(output,"shadows.csv"),"w") do shadows
            println(ledger,"episode,case,step,source_frame,target_frame,source_time,target_time,speed,command,route_s,cte,heading,raw_steer,raw_throttle,raw_brake,desired_steer,desired_throttle,desired_brake,recommended_steer,recommended_throttle,recommended_brake,previous_actual,executed_steer,executed_throttle,executed_brake,next_s,next_cte,next_heading,terminal,source_sha256")
            println(shadows,"episode,step,source_frame,source_sha256,policy_input_sha256,model,steer,drive,latency_ms")
            for(ep,id) in enumerate(plan["case_ids"])
                current=reset_recovery!(session;case_id=id,seed=plan["seeds"][ep],mode=:collect);prepared=preparation_status(session);initial=current;steps=0
                for step in 1:(prepared.ready ? 20 : 0)
                    current.terminal!=0&&break;info=teacher_information(session);info.frame==current.camera.id&&abs(info.previous_actual-current.applied[1])<1e-6||error("weatherlabeltiming");hash=JuliaFunE2E._image_hash(current.camera.image)
                    for(name,m) in zip(plan["model_names"],models)
                        started=time_ns();shadow=probe_shadow(m,current.camera.image,current.camera.speed,current.command);ms=(time_ns()-started)/1e6;println(shadows,join((ep,step,current.camera.id,hash,shadow.input_sha256,name,shadow.steer,shadow.drive,ms),","))
                    end
                    next=step_recovery!(session);next.camera.id==current.camera.id+1&&abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5||error("weathernativefeedback");maximum(abs.(collect(next.applied).-collect(info.recommended)))<1e-6||error("teacheronlyactuation")
                    println(ledger,join((ep,id,step,current.camera.id,next.camera.id,current.camera.timestamp,next.camera.timestamp,current.camera.speed,current.command,current.s,current.signed_cte,current.signed_heading,info.raw...,info.desired...,info.recommended...,info.previous_actual,next.applied...,next.s,next.signed_cte,next.signed_heading,next.terminal,hash),","));flush(ledger);flush(shadows);current=next;steps=step;samples+=1
                end
                push!(results,Dict("episode"=>ep,"case"=>id,"seed"=>plan["seeds"][ep],"ready"=>prepared.ready,"preparation_ticks"=>prepared.ticks,"teacher_steps"=>steps,"initial_s"=>initial.s,"final_s"=>current.s,"final_cte"=>current.signed_cte,"final_heading"=>current.signed_heading,"terminal"=>current.terminal,"collisions"=>current.camera.collisions,"lane_invasions"=>current.camera.lane_invasions,"model_driving"=>false));open(joinpath(output,"progress.toml"),"w") do io;TOML.print(io,Dict("completed_resets"=>ep,"results"=>results));end;println(results[end]);flush(stdout)
            end
          end
        end
    finally
        close_carla!(session)
    end
    fit_parameter_hash.(models)==before||error("shadowweightschanged");open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("split"=>"weather_hypothesis_DEV","results"=>results,"samples"=>samples,"online_model_forwards"=>3samples,"model_parameters_unchanged"=>true,"model_driving"=>false,"training"=>0,"heldout"=>0));end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&weather_pair_main()
