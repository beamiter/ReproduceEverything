#!/usr/bin/env julia
include("run_carla_matched.jl")
function probe_shadow(model,image,speed,command)
    obs=route_observation(image,speed,command);c=zeros(Float32,3,1);c[obs.command]=1
    raw=visual_actions(model,reshape(obs.image,size(obs.image)...,1),Float32[obs.speed],c)[:,1]
    all(isfinite,raw) || error("nonfinite shadow policy")
    bytes=vcat(collect(reinterpret(UInt8,vec(obs.image))),collect(reinterpret(UInt8,Float32[obs.speed/8f0])),collect(reinterpret(UInt8,vec(c))))
    (;steer=raw[1],drive=raw[2],input_sha256=bytes2hex(JuliaFunE2E.sha256(bytes)))
end
function parse_preparation_status(line,frame)
    parts=split(line)
    length(parts)==4 && parts[1]=="PREPSTATUS" && parts[2] in ("0","1") || error("invalid preparation status")
    ticks=parse(Int,parts[3]);observed=parse(Int,parts[4])
    0<=ticks<=32 && observed==frame || error("unaligned preparation status")
    (;ready=parts[2]=="1",ticks)
end
function preparation_status(session)
    session.mode===:collect && !session.closed || error("preparation query requires collection")
    println(session.io,"PREP_STATUS");flush(session.io)
    JuliaFunE2E._carla_bounded_read(session.io,session.timeout) do
        parse_preparation_status(readline(session.io),session.previous_frame)
    end
end
function state_probe_main(args=ARGS;prepared=false)
    if "--help" in args;println("12 hypothesis-development resets,teacher only actuation,two frozen shadows: --plan --client-path --output; no training or policy driving");return;end
    allowed=Set(["--action","--plan","--client-path","--collection","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid state probe options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in ("--action","--plan","--output")) || error("state probe options required")
    action=option("--action");action in ("collect","replay") || error("state probe action")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty");plan=TOML.parsefile(option("--plan"))
    for (p,h) in zip(plan["input_paths"],plan["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(p)))==h || error("frozen input changed");end
    models=[deserialize(plan[k])["model"] for k in ("old_two_checkpoint","new_six_checkpoint")];before=fit_parameter_hash.(models)
    if action=="replay"
        root=option("--collection");isempty(root) && error("replay collection required");rows=_minimal_csv(joinpath(root,"ledger.csv"));shadows=_minimal_csv(joinpath(root,"shadows.csv"));length(rows)==length(shadows) || error("replay row linkage")
        n=length(rows);mkpath(output);differences=Float64[]
        if n>0
            images=Array{Float32}(undef,64,40,3,n);speeds=Vector{Float32}(undef,n);commands=zeros(Float32,3,n)
            for (i,r) in enumerate(rows)
                file=joinpath(root,"telemetry","episode"*r["episode"],"frame"*lpad(r["source_frame"],8,'0')*".rgb");bytes=read(file);length(bytes)==7680 || error("replayRGBsize")
                image=permutedims(reshape(Float32.(bytes)./255f0,3,64,40),(2,3,1));JuliaFunE2E._image_hash(image)==r["source_sha256"]==shadows[i]["source_sha256"] || error("replay actual tensor changed")
                images[:,:,:,i]=image;speeds[i]=parse(Float32,r["speed"]);commands[parse(Int,r["command"]),i]=1
                b=vcat(collect(reinterpret(UInt8,vec(image))),collect(reinterpret(UInt8,Float32[speeds[i]/8f0])),collect(reinterpret(UInt8,commands[:,i])))
                bytes2hex(JuliaFunE2E.sha256(b))==shadows[i]["policy_input_sha256"] || error("replaycontextchanged")
            end
            for (model,prefix) in zip(models,("old","new"))
                pred=visual_actions(model,images,speeds,commands)
                saved=reduce(hcat,[parse.(Float32,[r[prefix*"_steer"],r[prefix*"_drive"]]) for r in shadows]);delta=Float64(maximum(abs.(pred.-saved)));delta<=2e-6 || error("replay prediction mismatch");push!(differences,delta)
            end
        end
        fit_parameter_hash.(models)==before || error("replay model mutated")
        open(joinpath(output,"proof.toml"),"w") do io;TOML.print(io,Dict("samples"=>n,"offline_batch_forwards"=>n>0 ? 2 : 0,"maximum_prediction_differences"=>differences,"all_tensor_context_hashes_match"=>true,"parameters_unchanged"=>true,"training"=>0);sorted=true);end
        return
    end
    isempty(option("--client-path")) && error("collect client path required")
    mkpath(output);results=Dict{String,Any}[];samples=0
    session=start_carla(;client_path=option("--client-path"),port=25200,timeout=25,exclusive=true,expected_map="Town01",lateral_jitter=0.,yaw_jitter=0.,sidecar_path=joinpath(@__DIR__,"carla",prepared ? "ready_sidecar.py" : "state_probe_sidecar.py"),sidecar_args=["--catalog",plan["catalog"],"--audit-output",abspath(joinpath(output,"telemetry"))],protocol="JFRECOVERY1")
    try
        open(joinpath(output,"ledger.csv"),"w") do ledger
          open(joinpath(output,"shadows.csv"),"w") do shadows
            println(ledger,"episode,case,step,source_frame,target_frame,source_time,target_time,speed,command,route_s,cte,heading,raw_steer,raw_throttle,raw_brake,desired_steer,desired_throttle,desired_brake,recommended_steer,recommended_throttle,recommended_brake,previous_actual,executed_steer,executed_throttle,executed_brake,next_s,next_cte,next_heading,terminal,source_sha256")
            println(shadows,"episode,case,step,source_frame,source_sha256,policy_input_sha256,old_steer,old_drive,new_steer,new_drive,old_latency_ms,new_latency_ms")
            for (ep,id) in enumerate(plan["case_ids"])
                current=reset_recovery!(session;case_id=id,seed=plan["seeds"][ep],mode=:collect);initial=current;steps=0
                preparation=prepared ? preparation_status(session) : (;ready=true,ticks=1)
                for step in 1:(preparation.ready ? (prepared ? 100 : 99) : 0)
                    current.terminal!=0 && break
                    info=teacher_information(session);hash=JuliaFunE2E._image_hash(current.camera.image);abs(info.previous_actual-current.applied[1])<1e-6 || error("stale teacher controller history")
                    started=time_ns();old=probe_shadow(models[1],current.camera.image,current.camera.speed,current.command);old_ms=(time_ns()-started)/1e6
                    started=time_ns();new=probe_shadow(models[2],current.camera.image,current.camera.speed,current.command);new_ms=(time_ns()-started)/1e6
                    old.input_sha256==new.input_sha256 && hash==JuliaFunE2E._image_hash(current.camera.image) || error("shadow inputs changed")
                    next=step_recovery!(session) # no model action can cross this boundary
                    next.camera.id==current.camera.id+1 && abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5 || error("source/action/feedback timing")
                    maximum(abs.(collect(next.applied).-collect(info.recommended)))<1e-5 || error("teacher recommendation was not executed")
                    println(ledger,join((ep,id,step,current.camera.id,next.camera.id,current.camera.timestamp,next.camera.timestamp,current.camera.speed,current.command,current.s,current.signed_cte,current.signed_heading,info.raw...,info.desired...,info.recommended...,info.previous_actual,next.applied...,next.s,next.signed_cte,next.signed_heading,next.terminal,hash),","))
                    println(shadows,join((ep,id,step,current.camera.id,hash,old.input_sha256,old.steer,old.drive,new.steer,new.drive,old_ms,new_ms),","));flush(ledger);flush(shadows)
                    current=next;steps=step;samples+=1
                end
                push!(results,Dict("episode"=>ep,"case"=>id,"seed"=>plan["seeds"][ep],"teacher_steps"=>steps,"preparation_ready"=>preparation.ready,"preparation_ticks"=>preparation.ticks,"initial_s"=>initial.s,"initial_cte"=>initial.signed_cte,"initial_heading"=>initial.signed_heading,"initial_speed"=>initial.camera.speed,"final_s"=>current.s,"final_cte"=>current.signed_cte,"final_heading"=>current.signed_heading,"terminal"=>current.terminal,"collisions"=>current.camera.collisions,"lane_invasions"=>current.camera.lane_invasions,"teacher_recovered"=>current.recovery_time>=0))
                open(joinpath(output,"progress.toml"),"w") do io;TOML.print(io,Dict("completed_resets"=>ep,"source_observations"=>samples,"results"=>results);sorted=true);end
                println(results[end]);flush(stdout)
            end
          end
        end
    finally
        close_carla!(session)
    end
    fit_parameter_hash.(models)==before || error("shadow checkpoint parameters mutated")
    open(joinpath(output,"summary.toml"),"w") do io
        TOML.print(io,Dict("split"=>"hypothesis_development_diagnostic","driver"=>"teacher","results"=>results,"source_observations"=>samples,"model_forward_calls"=>2samples,"model_parameters_unchanged"=>true,"model_driving"=>false,"training"=>0,"heldout"=>0);sorted=true)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && state_probe_main()
