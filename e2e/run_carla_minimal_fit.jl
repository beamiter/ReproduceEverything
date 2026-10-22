#!/usr/bin/env julia
using LinearAlgebra,Statistics
include("run_carla_recovery.jl")
struct MinimalFitStop <: Exception
    reason::String
end
fit_parameter_vector(model)=vcat((vec(p) for p in Flux.trainables(model))...)
fit_parameter_hash(model)=bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,fit_parameter_vector(model))))
function fit_metrics(model,data)
    y=visual_actions(model,data.images,data.speeds,data.commands);error=y.-data.labels
    Dict{String,Any}("loss"=>Float64(JuliaFunE2E._visual_loss(model,data.images,data.speeds,data.labels,data.commands)),
        "steer_mae"=>Float64(mean(abs,error[1,:])),"steer_max"=>Float64(maximum(abs,error[1,:])),"drive_mae"=>Float64(mean(abs,error[2,:])),"drive_max"=>Float64(maximum(abs,error[2,:])),
        "wrong_sign"=>count(i->abs(data.labels[1,i])>.02 && y[1,i]*data.labels[1,i]<0,axes(y,2)),"saturated"=>count(x->abs(x)>.99,y))
end
fit_passed(m)=m["loss"]<=1e-4 && m["steer_mae"]<=.005 && m["steer_max"]<=.02 && m["drive_mae"]<=.02 && m["drive_max"]<=.05 && m["wrong_sign"]==0
function gradient_fixture()
    Random.seed!(66000);model=Flux.f64(VisualDrivingPolicy(navigation=true));rng=MersenneTwister(66000)
    x=0.2 .+ 0.6 .* rand(rng,64,40,3,2);v=[1.,3.];c=[0. 0.;1. 1.;0. 0.];y=[-.25 .3;.4 .2]
    loss,g=Flux.withgradient(m->JuliaFunE2E._visual_loss(m,x,v,y,c),model);gradient=g[1]
    coordinates=[("conv1",model.encoder[1].weight,gradient.encoder.layers[1].weight),("encoder_dense",model.encoder[5].weight,gradient.encoder.layers[5].weight),
                 ("head_weight",model.head[2].weight,gradient.head.layers[2].weight),("head_bias",model.head[2].bias,gradient.head.layers[2].bias)]
    rows=Dict{String,Any}[]
    for (name,p,ad) in coordinates
        index=argmax(abs.(ad));old=p[index];epsilon=1e-6
        p[index]=old+epsilon;plus=JuliaFunE2E._visual_loss(model,x,v,y,c)
        p[index]=old-epsilon;minus=JuliaFunE2E._visual_loss(model,x,v,y,c);p[index]=old
        fd=(plus-minus)/(2epsilon);error=abs(fd-ad[index]);relative=error/max(abs(fd),abs(ad[index]),1e-12)
        ok=error<=1e-7 || relative<=.005
        push!(rows,Dict("parameter"=>name,"analytic"=>Float64(ad[index]),"central_difference"=>Float64(fd),"absolute_error"=>Float64(error),"relative_error"=>Float64(relative),"passed"=>ok))
    end
    all(r["passed"] for r in rows) || error("numeric gradient fixture failed; no fitting")
    Dict("loss"=>Float64(loss),"coordinates"=>rows,"passed"=>true)
end
function optimizer_audit(initial,single)
    a=deepcopy(initial);b=deepcopy(initial);reset=deepcopy(initial)
    actual=fit_visual_policy!(a,single;epochs=2,batchsize=1,lr=.0003,seed=66000)
    opt=Flux.setup(Flux.Adam(.0003f0),b)
    for step in 1:2
        _,g=Flux.withgradient(m->JuliaFunE2E._visual_loss(m,single.images,single.speeds,single.labels,single.commands),b)
        Flux.update!(opt,b,g[1])
    end
    for step in 1:2;fit_visual_policy!(reset,single;epochs=1,batchsize=1,lr=.0003,seed=66000);end
    parity=fit_parameter_hash(a)==fit_parameter_hash(b);parity || error("actual trainer differs from two continuous Adam steps")
    delta=norm(Float64.(fit_parameter_vector(a).-fit_parameter_vector(reset)));delta>0 || error("Adam reset negative control did not separate")
    Dict("continuous_manual_equals_original_trainer"=>parity,"reset_state_parameter_difference"=>delta,"original_cnn_gradient"=>Float64(actual.first_cnn_gradient_norm),"updates"=>6)
end
function fit_one(initial,data,folder;seed,maxupdates=800,maxseconds=120)
    model=deepcopy(initial);mkpath(folder);initial_vector=copy(fit_parameter_vector(model));previous=copy(initial_vector);initial_cnn=copy(model.encoder[1].weight)
    started=time();completed=0;reason="update_budget";first_cnn_gradient=0.;max_gradient=0.;rows=Dict{String,Any}[]
    function record(step;gradient=true)
        m=fit_metrics(model,data);loss,g=Flux.withgradient(z->JuliaFunE2E._visual_loss(z,data.images,data.speeds,data.labels,data.commands),model)
        gv=fit_parameter_vector(g[1]);all(isfinite,gv) && isfinite(loss) || error("nonfinite actual gradient")
        cnn=norm(g[1].encoder.layers[1].weight);first_cnn_gradient==0 && (first_cnn_gradient=Float64(cnn));max_gradient=max(max_gradient,Float64(norm(gv)))
        now=fit_parameter_vector(model);change=norm(Float64.(now.-previous));previous=copy(now)
        row=merge(m,Dict("step"=>step,"elapsed_seconds"=>time()-started,"cnn_gradient_norm"=>Float64(cnn),"total_gradient_norm"=>Float64(norm(gv)),"update_norm"=>change,"parameter_sha256"=>fit_parameter_hash(model)))
        push!(rows,row);m
    end
    callback=(epoch,indices,x)->begin
        completed=epoch-1;m=record(completed)
        if fit_passed(m);throw(MinimalFitStop("fit_threshold"));end
        time()-started>=maxseconds && throw(MinimalFitStop("time_budget"))
    end
    try
        fit_visual_policy!(model,data;epochs=maxupdates,batchsize=size(data.images,4),lr=.0003,seed=seed,batch_audit=callback)
        completed=maxupdates;record(completed)
    catch err
        err isa MinimalFitStop || rethrow();reason=err.reason
    end
    final=fit_metrics(model,data);first_cnn_gradient>0 || error("CNN gradient path not established")
    change=norm(Float64.(fit_parameter_vector(model).-initial_vector));cnn_change=norm(Float64.(model.encoder[1].weight.-initial_cnn))
    completed==0 || (change>0 && cnn_change>0) || error("actual encoder parameters did not update")
    open(joinpath(folder,"steps.csv"),"w") do io
        keys=["step","elapsed_seconds","loss","steer_mae","steer_max","drive_mae","drive_max","wrong_sign","saturated","cnn_gradient_norm","total_gradient_norm","update_norm","parameter_sha256"]
        println(io,join(keys,","));for row in rows;println(io,join((row[k] for k in keys),","));end
    end
    outputs=visual_actions(model,data.images,data.speeds,data.commands);Flux.testmode!(model);eval=visual_actions(model,data.images,data.speeds,data.commands);Flux.trainmode!(model)
    outputs==eval || error("train/eval fixed outputs differ")
    file=joinpath(folder,"diagnostic-policy.jls");serialize(file,Dict("format"=>1,"backend"=>"carla-road","model"=>model,"diagnostic_only"=>true,"training_frames"=>size(data.images,4),"optimizer_saved"=>false))
    restored=deserialize(file)["model"];same=fit_parameter_hash(model)==fit_parameter_hash(restored) && visual_actions(restored,data.images,data.speeds,data.commands)==outputs
    same || error("checkpoint roundtrip changed parameters/outputs")
    parts=Dict{String,Any}()
    for side in ("left","right")
        ids=findall(==(side),data.sides);isempty(ids) && continue
        parts[side]=fit_metrics(model,(;images=data.images[:,:,:,ids],speeds=data.speeds[ids],labels=data.labels[:,ids],commands=data.commands[:,ids]))
    end
    result=Dict("success"=>fit_passed(final),"updates"=>completed,"reason"=>reason,"initial"=>first(rows),"final"=>final,"elapsed_seconds"=>time()-started,"samples"=>size(data.images,4),"first_cnn_gradient"=>first_cnn_gradient,"maximum_gradient_norm"=>max_gradient,"total_parameter_change"=>change,"cnn_parameter_change"=>cnn_change,"checkpoint_roundtrip_exact"=>same,"train_eval_equal"=>true,"parts"=>parts)
    open(joinpath(folder,"result.toml"),"w") do io;TOML.print(io,result;sorted=true);end
    println(basename(folder),": success=",result["success"]," updates=",completed," stop=",reason);flush(stdout);result
end
function minimal_fit_main(args=ARGS)
    if "--help" in args;println("Audited TRAIN-only eight-frame fit: --teacher-data --dagger-data --checkpoint --selection --output; no CARLA");return;end
    allowed=Set(["--teacher-data","--dagger-data","--checkpoint","--selection","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid minimal-fit options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in allowed) || error("all fit options required")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty");mkpath(output)
    selection=_minimal_csv(option("--selection"));length(selection)==8 || error("frozen8 required")
    data=load_control_dataset([option("--teacher-data"),option("--dagger-data")];target=:desired);size(data.images,4)==7482 || error("source training count changed")
    groups=Dict{String,Vector{Int}}();contradictions=0;duplicates=0
    for i in axes(data.images,4)
        bytes=vcat(collect(reinterpret(UInt8,vec(data.images[:,:,:,i]))),collect(reinterpret(UInt8,Float32[data.speeds[i]/8f0])),collect(reinterpret(UInt8,vec(data.commands[:,i]))))
        key=bytes2hex(JuliaFunE2E.sha256(bytes));ids=get!(groups,key,Int[])
        if !isempty(ids);duplicates+=1;contradictions+=Int(maximum(abs.(data.labels[:,first(ids)].-data.labels[:,i]))>1e-5);end
        push!(ids,i)
    end
    audit=Dict("train_samples"=>7482,"unique_actual_inputs"=>length(groups),"exact_duplicate_inputs"=>duplicates,"conflicting_desired_targets"=>contradictions)
    open(joinpath(output,"input-audit.toml"),"w") do io;TOML.print(io,audit;sorted=true);end
    ids=parse.(Int,[r["index"] for r in selection]);chosen=(;images=data.images[:,:,:,ids],speeds=data.speeds[ids],labels=data.labels[:,ids],commands=data.commands[:,ids],split=:train,sides=[r["side"] for r in selection])
    for (i,row) in enumerate(selection)
        JuliaFunE2E._image_hash(chosen.images[:,:,:,i])==row["tensor_sha256"] || error("selected input hash mismatch")
        maximum(abs.(Float64.(chosen.labels[:,i]).-parse.(Float64,[row["desired_steer"],row["desired_drive"]])))<1e-6 || error("selected target mismatch")
    end
    initial=deserialize(option("--checkpoint"))["model"];initial isa VisualDrivingPolicy && sum(length,Flux.trainables(initial))==36626 || error("original raw model required")
    gradcheck=gradient_fixture();open(joinpath(output,"gradient-fixture.toml"),"w") do io;TOML.print(io,gradcheck;sorted=true);end
    subset(ix)=(;images=chosen.images[:,:,:,ix],speeds=chosen.speeds[ix],labels=chosen.labels[:,ix],commands=chosen.commands[:,ix],split=:train,sides=chosen.sides[ix])
    optimizer=optimizer_audit(initial,subset([1]));open(joinpath(output,"optimizer-audit.toml"),"w") do io;TOML.print(io,optimizer;sorted=true);end
    results=Dict{String,Any}[]
    for (i,(name,indices)) in enumerate([("single_left",[1]),("single_right",[5]),("left4",collect(1:4)),("right4",collect(5:8)),("both8",collect(1:8))])
        push!(results,merge(fit_one(initial,subset(indices),joinpath(output,name);seed=66000+i),Dict("level"=>name)))
        open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed"=>length(results),"max_fits"=>5,"model_inputs"=>["RGB","measured speed","navigation"],"native_runs"=>0,"heldout"=>0);sorted=true);end
    end
end
function _minimal_csv(path)
    rows=split.(readlines(path),",");[Dict(rows[1].=>r) for r in rows[2:end]]
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && minimal_fit_main()
