include("run_carla_ready_probe.jl")

function ready_policy_status(session)
    session.mode===:infer && !session.closed || error("policy status requires inference session")
    println(session.io,"PREP_STATUS");flush(session.io)
    JuliaFunE2E._carla_bounded_read(session.io,session.timeout) do
        parse_preparation_status(readline(session.io),session.previous_frame)
    end
end
ready_policy_control(shadow)=(clamp(shadow.steer,-.7f0,.7f0),clamp(shadow.drive,0f0,.6f0),clamp(-shadow.drive,0f0,1f0))
function ready_governor_control(shadow,speed)
    isfinite(speed)&&speed>=0||error("finite measured speed required")
    drive=clamp(.7f0*(3f0-Float32(speed)),-1f0,.6f0)
    (ready_policy_control(shadow)[1],max(drive,0f0),max(-drive,0f0))
end
function ready_policy_observation(session,image,speed,command)
    try
        route_observation(image,speed,command)
    catch
        JuliaFunE2E.emergency_stop_carla!(session);rethrow()
    end
end

function ready_policy_main(args=ARGS)
    allowed=Set(["--action","--plan","--client-path","--output","--collection"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid ready policy options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in ("--action","--plan","--output")) || error("required ready policy paths")
    plan=TOML.parsefile(option("--plan"));for (p,h) in zip(plan["input_paths"],plan["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(p)))==h || error("frozen policy input changed");end
    output=abspath(option("--output"));isdir(output)&&!isempty(readdir(output))&&error("output exists;no repeat");mkpath(output)
    model=deserialize(plan["checkpoint"])["model"];before=fit_parameter_hash(model);action=option("--action")
    if action=="replay"
        root=option("--collection");rows=_minimal_csv(joinpath(root,"trace.csv"));selected=filter(r->r["model_forward"]=="1",rows);n=length(selected)
        images=Array{Float32}(undef,64,40,3,n);speeds=Vector{Float32}(undef,n);commands=zeros(Float32,3,n)
        for (i,r) in enumerate(selected)
            bytes=read(joinpath(root,r["input_file"]));length(bytes)==30720||error("actual policy tensor size");image=reshape(copy(reinterpret(Float32,bytes)),64,40,3)
            JuliaFunE2E._image_hash(image)==r["policy_sha256"]||error("actual policy tensor changed")
            images[:,:,:,i]=image;speeds[i]=parse(Float32,r["speed"]);command=parse(Int,r["command"]);commands[command,i]=1
            context=vcat(bytes,collect(reinterpret(UInt8,Float32[speeds[i]/8f0])),collect(reinterpret(UInt8,commands[:,i])))
            bytes2hex(JuliaFunE2E.sha256(context))==r["policy_input_sha256"]||error("policy context mismatch")
        end
        delta=0.
        if n>0
            raw=visual_actions(model,images,speeds,commands);saved=reduce(hcat,[parse.(Float32,[r["raw_steer"],r["raw_drive"]]) for r in selected]);delta=Float64(maximum(abs.(raw.-saved)));delta<=2e-6||error("policy replay mismatch")
        end
        fit_parameter_hash(model)==before||error("model mutated")
        open(joinpath(output,"proof.toml"),"w") do io;TOML.print(io,Dict("samples"=>n,"offline_batch_forwards"=>(n>0 ? 1 : 0),"maximum_prediction_difference"=>delta,"parameters_unchanged"=>true,"all_actual_input_hashes_match"=>true));end
        return
    end
    action=="collect"||error("unknown ready policy action");results=Dict{String,Any}[];samples=0;forwards=0
    session=start_carla(;client_path=option("--client-path"),port=25200,timeout=25,exclusive=true,expected_map=get(plan,"map","Town01"),lateral_jitter=0.,yaw_jitter=0.,sidecar_path=get(plan,"sidecar_path",joinpath(@__DIR__,"carla","ready_policy_sidecar.py")),sidecar_args=["--catalog",plan["catalog"],"--audit-output",joinpath(output,"telemetry")],protocol="JFRECOVERY1")
    try
      open(joinpath(output,"trace.csv"),"w") do trace
        println(trace,"episode,case,side,condition,mode,step,source_frame,target_frame,source_time,target_time,speed,command,model_forward,raw_steer,raw_drive,requested_steer,requested_throttle,requested_brake,applied_steer,applied_throttle,applied_brake,source_s,source_cte,source_heading,next_s,next_cte,next_heading,terminal,source_sha256,policy_sha256,policy_input_sha256,latency_ms,input_file")
        for ep in eachindex(plan["case_ids"])
            id=plan["case_ids"][ep];seed=plan["seeds"][ep];mode=Symbol(plan["modes"][ep]);mode in (:normal,:black,:frozen,:shuffle,:speed_only,:fixed,:governor)||error("unknown mode");mode===:governor&&!get(plan,"allow_speed_governor",false)&&error("governor requires explicit diagnostic plan");current=reset_recovery!(session;case_id=id,seed,mode=:infer);initial=current;prepared=ready_policy_status(session)
            frozen=copy(current.camera.image);rng=MersenneTwister(seed);steps=0;latencies=Float64[];errors=Float64[abs(current.signed_cte)];headings=Float64[abs(current.signed_heading)];rates=Float64[];laststeer=current.applied[1];dir="episode"*string(ep);mkpath(joinpath(output,dir))
            for step in 1:(prepared.ready ? 200 : 0)
                current.terminal!=0&&break
                current.camera.teacher==(0f0,0f0,0f0)||error("teacher labels leaked into inference transport")
                learned=mode in (:normal,:black,:frozen,:shuffle,:governor);pixels=intervene_image(current.camera.image,learned&&mode!==:governor ? mode : :normal,frozen,rng)
                obs=ready_policy_observation(session,pixels,current.camera.speed,current.command);hash=JuliaFunE2E._image_hash(current.camera.image);policyhash=JuliaFunE2E._image_hash(obs.image)
                started=time_ns();shadow=learned ? probe_shadow(model,obs.image,obs.speed,obs.command) : (;steer=0f0,drive=0f0,input_sha256="unused")
                control=mode===:governor ? ready_governor_control(shadow,obs.speed) : learned ? ready_policy_control(shadow) : mode===:fixed ? (0f0,.2f0,0f0) : (0f0,clamp(.7f0*(3f0-obs.speed),0f0,.6f0),clamp(.7f0*(obs.speed-3f0),0f0,1f0))
                latency=(time_ns()-started)/1e6;push!(latencies,latency);inputfile=learned ? joinpath(dir,"input"*string(step)*".f32") : "unused"
                learned&&write(joinpath(output,inputfile),reinterpret(UInt8,vec(obs.image)))
                next=step_recovery!(session,control);next.camera.id==current.camera.id+1&&abs(next.camera.timestamp-current.camera.timestamp-.05)<1e-5||error("real policy action/feedback alignment")
                expected=limited_contract_control(control,Float64(current.applied[1]));maximum(abs.(collect(next.applied).-collect(expected)))<1e-6||error("actual actuator submission mismatch")
                println(trace,join((ep,id,plan["sides"][ep],plan["conditions"][ep],mode,step,current.camera.id,next.camera.id,current.camera.timestamp,next.camera.timestamp,obs.speed,obs.command,Int(learned),shadow.steer,shadow.drive,control...,next.applied...,current.s,current.signed_cte,current.signed_heading,next.s,next.signed_cte,next.signed_heading,next.terminal,hash,policyhash,shadow.input_sha256,latency,inputfile),","));flush(trace)
                push!(rates,abs(Float64(next.applied[1]-laststeer))/.05);laststeer=next.applied[1];push!(errors,abs(next.signed_cte));push!(headings,abs(next.signed_heading));current=next;steps=step;samples+=1;forwards+=Int(learned)
            end
            result=Dict{String,Any}("episode"=>ep,"case"=>id,"side"=>plan["sides"][ep],"condition"=>plan["conditions"][ep],"mode"=>string(mode),"seed"=>seed,"ready"=>prepared.ready,"preparation_ticks"=>prepared.ticks,"steps"=>steps,"success"=>current.terminal==1,"terminal"=>current.terminal,"timeout"=>current.terminal==0,"collisions"=>current.camera.collisions,"lane_invasions"=>current.camera.lane_invasions,"initial_s"=>initial.s,"route_progress"=>current.s,"route_completion"=>min(current.s/current.total,1.),"goal_distance"=>current.goal_distance,"final_cte"=>current.signed_cte,"final_heading"=>current.signed_heading,"max_cte"=>maximum(errors),"max_heading"=>maximum(headings),"rms_cte"=>sqrt(mean(abs2,errors)),"rms_heading"=>sqrt(mean(abs2,headings)),"recovered"=>current.recovery_time>=0,"recovery_time"=>current.recovery_time,"max_steer_rate"=>isempty(rates) ? 0. : maximum(rates),"latency"=>isempty(latencies) ? Dict("samples"=>0) : carla_toml(JuliaFunE2E._offline_latency(latencies)))
            push!(results,result);open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed_resets"=>ep,"source_observations"=>samples,"online_model_forwards"=>forwards,"main_driver"=>"frozen Julia policy or declared simple baseline;no teacher after ready","training"=>0,"heldout"=>0));end
            println(result);flush(stdout)
        end
      end
    finally
        close_carla!(session)
    end
    fit_parameter_hash(model)==before||error("policy changed during evaluation")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&ready_policy_main()
