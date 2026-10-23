include("run_carla_minimal_fit.jl")
include("causal_history.jl")

function load_history_data(root,role;repeated=false)
    rows=_minimal_csv(joinpath(root,role*".csv"));n=length(rows)
    x=reshape(copy(reinterpret(Float32,read(joinpath(root,role*"-history.f32")))) ,64,40,9,n)
    all(z->isfinite(z)&&0<=z<=1,x)||error("invalid history tensor")
    for (i,r) in enumerate(rows)
        bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,vec(x[:,:,:,i]))))==r["history_tensor_sha256"]||error("frozen history tensor changed")
        JuliaFunE2E._image_hash(x[:,:,7:9,i])==r["current_tensor_sha256"]||error("current frame changed")
    end
    v=parse.(Float32,[r["speed"] for r in rows]);c=zeros(Float32,3,n);for(i,r) in enumerate(rows);c[parse(Int,r["command"]),i]=1;end
    y=reduce(hcat,[parse.(Float32,[r["steer"],r["drive"]]) for r in rows])
    (;images=repeated ? repeat_current(x) : x,speeds=v,commands=c,labels=y,rows)
end
function history_metrics(pred,data)
    function part(ids)
        isempty(ids)&&return Dict{String,Any}("samples"=>0)
        e=pred[:,ids].-data.labels[:,ids]
        Dict{String,Any}("samples"=>length(ids),"steer_mae"=>Float64(mean(abs,e[1,:])),"steer_max"=>Float64(maximum(abs,e[1,:])),"drive_mae"=>Float64(mean(abs,e[2,:])),"drive_max"=>Float64(maximum(abs,e[2,:])),
            "loss"=>Float64(mean(abs2,reshape(Float32[1,.2],2,1).*e)),"wrong_sign"=>count(i->abs(data.labels[1,i])>.02&&pred[1,i]*data.labels[1,i]<0,ids),"obvious_wrong_sign"=>count(i->abs(data.labels[1,i])>.02&&abs(pred[1,i])>.05&&pred[1,i]*data.labels[1,i]<0,ids))
    end
    parts=Dict{String,Any}()
    for side in ("left","right","straight")
        ids=findall(r->r["side"]==side,data.rows);parts[side]=part(ids)
        for driver in ("teacher","learner");parts[side*"_"*driver]=part(filter(i->data.rows[i]["driver"]==driver,ids));end
        for sign in ("negative","positive","near_zero")
            chosen=filter(i->sign=="negative" ? data.labels[1,i]<-.02 : sign=="positive" ? data.labels[1,i]>.02 : abs(data.labels[1,i])<=.02,ids);parts[side*"_"*sign]=part(chosen)
        end
    end
    Dict("overall"=>part(collect(axes(pred,2))),"parts"=>parts)
end
function history_prediction(model,data)
    y=history_actions(model,data.images,data.speeds,data.commands);all(isfinite,y)||error("nonfinite predictions");y
end
function causal_update!(model,opt,data,ids)
    x=data.images[:,:,:,ids];v=data.speeds[ids];y=data.labels[:,ids];c=data.commands[:,ids]
    loss,g=Flux.withgradient(m->history_loss(m,x,v,y,c),model)
    isfinite(loss)&&all(isfinite,fit_parameter_vector(g[1]))||error("nonfinite actual gradient")
    norms=[Float64(norm(g[1].encoder.layers[1].weight[:,:,ix,:])) for ix in (1:3,4:6,7:9)]
    Flux.update!(opt,model,g[1]);(;loss=Float64(loss),norms)
end
function causal_fit_main(args=ARGS)
    length(args)==4&&args[1]=="--plan"&&args[3]=="--output"||error("--plan --output required")
    plan=TOML.parsefile(args[2]);out=abspath(args[4]);ispath(out)&&error("no repeated training");mkpath(out)
    for(p,h) in zip(plan["input_paths"],plan["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(p)))==h||error("frozen input changed");end
    base=deserialize(plan["checkpoint"])["model"];basehash=fit_parameter_hash(base);initial=causal_policy(base);init_hash=fit_parameter_hash(initial)
    train=[load_history_data(plan["root"],"train";repeated=b) for b in (true,false)];dev=[load_history_data(plan["root"],"development";repeated=b) for b in (true,false)]
    maximum(abs.(history_prediction(initial,train[1]).-visual_actions(base,train[1].images[:,:,7:9,:],train[1].speeds,train[1].commands)))<=2e-6||error("repeated-frame initializer no longer matches original")
    models=[deepcopy(initial),deepcopy(initial)];all(m->fit_parameter_hash(m)==init_hash,models)||error("unequal initialization");models[1].encoder[1].weight!==models[2].encoder[1].weight||error("shared model storage")
    opts=[Flux.setup(Flux.Adam(.0003f0),m) for m in models];initial_scores=[Dict("train"=>history_metrics(history_prediction(m,t),t),"development"=>history_metrics(history_prediction(m,d),d)) for(m,t,d) in zip(models,train,dev)]
    rng=MersenneTwister(1511001);exposures=zeros(Int,512);updates=0;reason="update_budget";firstnorms=Vector{Float64}[];started=time()
    open(joinpath(out,"updates.csv"),"w") do log
        println(log,"update,arm,loss,past2_gradient,past1_gradient,current_gradient,slot_order_sha256,images_exposed")
        for epoch in 1:100
            order=randperm(rng,512)
            for at in 1:64:512
                if time()-started>=180;reason="shared_time_budget";break;end
                ids=order[at:at+63];hash=bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids)))
                for(arm,(model,opt,data)) in enumerate(zip(models,opts,train))
                    z=causal_update!(model,opt,data,ids);updates==0&&push!(firstnorms,z.norms)
                    println(log,join((updates+1,arm,z.loss,z.norms...,hash,(updates+1)*64),","))
                end
                exposures[ids].+=1;updates+=1;flush(log)
                if updates%100==0;println("paired_updates=",updates," exposure_per_arm=",sum(exposures));flush(stdout);end
            end
            reason=="shared_time_budget"&&break
        end
    end
    elapsed=time()-started;results=Dict{String,Any}[]
    for(arm,(name,model,opt,t,d)) in enumerate(zip(("repeated_current","real_past"),models,opts,train,dev))
        folder=joinpath(out,name);mkpath(folder);pt=history_prediction(model,t);pd=history_prediction(model,d)
        final=Dict("train"=>history_metrics(pt,t),"development"=>history_metrics(pd,d));Flux.testmode!(model);pt==history_prediction(model,t)&&pd==history_prediction(model,d)||error("train/inference mode mismatch")
        file=joinpath(folder,"diagnostic-policy.jls");serialize(file,Dict("model"=>model,"optimizer"=>opt,"optimizer_saved"=>true,"format"=>1,"backend"=>"causal_rgb3","diagnostic_only"=>true,"history_slots"=>3,"input_order"=>"oldest_to_current","padding"=>"first_ready_frame_repeat"))
        restored=deserialize(file)["model"];fit_parameter_hash(restored)==fit_parameter_hash(model)&&pt==history_prediction(restored,t)&&pd==history_prediction(restored,d)||error("checkpoint roundtrip changed")
        all(>(0),firstnorms[arm])&&norm(model.encoder[1].weight.-initial.encoder[1].weight)>0||error("history encoder did not train")
        for(role,pred) in (("train",pt),("development",pd));open(joinpath(folder,role*"-predictions.f32"),"w") do f;write(f,pred);end;end
        result=Dict("arm"=>name,"updates"=>updates,"current_sample_exposure"=>sum(exposures),"RGB_slot_exposure"=>3sum(exposures),"initial_parameter_sha256"=>init_hash,"final_parameter_sha256"=>fit_parameter_hash(model),"parameter_count"=>sum(length,Flux.trainables(model)),"first_encoder_slot_gradient_norms"=>firstnorms[arm],"cnn_parameter_change"=>Float64(norm(model.encoder[1].weight.-initial.encoder[1].weight)),"initial"=>initial_scores[arm],"final"=>final,"checkpoint_roundtrip_exact"=>true,"train_inference_equal"=>true,"optimizer_saved"=>true,"original_optimizer_restored"=>false)
        open(joinpath(folder,"result.toml"),"w") do f;TOML.print(f,result;sorted=true);end;push!(results,result)
    end
    fit_parameter_hash(base)==basehash||error("protected original weights changed")
    open(joinpath(out,"exposure.csv"),"w") do f;println(f,"slot,exposure");for i in 1:512;println(f,i,",",exposures[i]);end;end
    open(joinpath(out,"summary.toml"),"w") do f;TOML.print(f,Dict("results"=>results,"paired_updates"=>updates,"shared_optimization_seconds"=>elapsed,"stop_reason"=>reason,"same_order_and_exposure"=>true,"min_slot_exposure"=>minimum(exposures),"max_slot_exposure"=>maximum(exposures),"development_optimized"=>false,"heldout"=>0,"original_parameter_sha256_unchanged"=>basehash));end
    println("complete paired updates=",updates,"; DEV gates and real control still unassessed");flush(stdout)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&causal_fit_main()
