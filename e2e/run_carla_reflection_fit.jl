include("run_carla_causal_fit.jl")
include("reflection_policy.jl")

function reflection_data(root,role)
    d=load_history_data(root,role)
    # Only current RGB enters either arm. Past frames, teacher state and GT do not.
    (;images=copy(d.images[:,:,7:9,:]),speeds=d.speeds,commands=d.commands,labels=d.labels,rows=d.rows)
end
function reflection_predict(m,d)
    y=visual_actions(m,d.images,d.speeds,d.commands)
    all(isfinite,y)||error("nonfinite prediction")
    y
end
function reflection_defect(m,d)
    a=reflection_predict(m,d)
    b=visual_actions(m,reverse(d.images;dims=1),d.speeds,mirror_navigation(d.commands))
    e=vcat(a[1:1,:].+b[1:1,:],a[2:2,:].-b[2:2,:])
    Dict("steer_mean"=>Float64(mean(abs,e[1,:])),"steer_max"=>Float64(maximum(abs,e[1,:])),
         "drive_mean"=>Float64(mean(abs,e[2,:])),"drive_max"=>Float64(maximum(abs,e[2,:])))
end
function reflection_update!(m,opt,d,ids)
    x=d.images[:,:,:,ids];v=d.speeds[ids];c=d.commands[:,ids];y=d.labels[:,ids]
    loss,g=Flux.withgradient(z->reflection_loss(z,x,v,y,c),m)
    isfinite(loss)&&all(isfinite,fit_parameter_vector(g[1]))||error("invalid actual gradient")
    cnn=Float64(norm(g[1].base.encoder.layers[1].weight))
    Flux.update!(opt,m,g[1]);(;loss=Float64(loss),cnn)
end
function reflection_main(args=ARGS)
    length(args)==4&&args[1]=="--plan"&&args[3]=="--output"||error("--plan --output required")
    p=TOML.parsefile(args[2]);out=abspath(args[4]);ispath(out)&&error("no repeat fitting");mkpath(out)
    for(f,h) in zip(p["input_paths"],p["input_sha256"])
        bytes2hex(JuliaFunE2E.sha256(read(f)))==h||error("frozen input changed: $f")
    end
    train=reflection_data(p["root"],"train");dev=reflection_data(p["root"],"development")
    size(train.images,4)==512&&size(dev.images,4)==40||error("fixed 512 TRAIN / 40 used DEV required")
    isempty(intersect(Set(r["episode"] for r in train.rows),Set(r["episode"] for r in dev.rows)))||error("episode leakage")
    isempty(intersect(Set(r["current_tensor_sha256"] for r in train.rows),Set(r["current_tensor_sha256"] for r in dev.rows)))||error("input leakage")
    initial=deserialize(p["checkpoint"])["model"];before=fit_parameter_hash(initial)
    models=[ReflectionDrivingPolicy(deepcopy(initial),b) for b in (false,true)]
    all(m->fit_parameter_hash(m)==before,models)||error("unequal weights")
    models[1].base.encoder[1].weight!==models[2].base.encoder[1].weight||error("shared weights")
    opts=[Flux.setup(Flux.Adam(.0003f0),m) for m in models]
    initial_scores=[Dict("train"=>history_metrics(reflection_predict(m,train),train),"development"=>history_metrics(reflection_predict(m,dev),dev),
        "train_symmetry"=>reflection_defect(m,train),"development_symmetry"=>reflection_defect(m,dev)) for m in models]
    rng=MersenneTwister(p["order_seed"]);exposures=zeros(Int,512);updates=0;firstnorm=zeros(2);reason="update_budget"
    started=time()
    open(joinpath(out,"updates.csv"),"w") do log
        println(log,"update,arm,loss,cnn_gradient_norm,slot_order_sha256,sample_exposure,cnn_view_exposure")
        for epoch in 1:100
            order=randperm(rng,512)
            for at in 1:64:512
                if time()-started>=p["max_shared_seconds"];reason="shared_time_budget";break;end
                ids=order[at:at+63];hash=bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids)))
                for arm in 1:2
                    z=reflection_update!(models[arm],opts[arm],train,ids)
                    updates==0&&(firstnorm[arm]=z.cnn)
                    println(log,join((updates+1,arm,z.loss,z.cnn,hash,64(updates+1),128(updates+1)),","))
                end
                updates+=1;exposures[ids].+=1;flush(log)
                updates%100==0&&(println("paired_updates=",updates);flush(stdout))
                updates>=p["max_updates"]&&break
            end
            (reason=="shared_time_budget"||updates>=p["max_updates"])&&break
        end
    end
    elapsed=time()-started;results=Dict{String,Any}[]
    for (arm,name) in enumerate(("identity_control","reflection"))
        m=models[arm];t=reflection_predict(m,train);d=reflection_predict(m,dev)
        final=Dict("train"=>history_metrics(t,train),"development"=>history_metrics(d,dev),"train_symmetry"=>reflection_defect(m,train),"development_symmetry"=>reflection_defect(m,dev))
        Flux.testmode!(m);t==reflection_predict(m,train)&&d==reflection_predict(m,dev)||error("mode discrepancy")
        folder=joinpath(out,name);mkpath(folder);file=joinpath(folder,"diagnostic-policy.jls")
        serialize(file,Dict("model"=>m,"optimizer"=>opts[arm],"optimizer_saved"=>true,"backend"=>"carla-reflection-v1","diagnostic_only"=>true,"format"=>1))
        restored=deserialize(file)["model"]
        fit_parameter_hash(restored)==fit_parameter_hash(m)&&t==reflection_predict(restored,train)&&d==reflection_predict(restored,dev)||error("roundtrip discrepancy")
        firstnorm[arm]>0&&norm(m.base.encoder[1].weight.-initial.encoder[1].weight)>0||error("encoder did not train")
        for(role,y) in (("train",t),("development",d));write(joinpath(folder,role*"-predictions.f32"),reinterpret(UInt8,vec(y)));end
        r=Dict("arm"=>name,"updates"=>updates,"sample_exposure"=>sum(exposures),"cnn_view_exposure"=>2sum(exposures),"unique_current_inputs"=>512,"parameter_count"=>sum(length,Flux.trainables(m)),
            "initial_parameter_sha256"=>before,"final_parameter_sha256"=>fit_parameter_hash(m),"first_cnn_gradient_norm"=>firstnorm[arm],"cnn_parameter_change"=>Float64(norm(m.base.encoder[1].weight.-initial.encoder[1].weight)),
            "initial"=>initial_scores[arm],"final"=>final,"checkpoint_roundtrip"=>true,"optimizer_saved"=>true)
        open(joinpath(folder,"result.toml"),"w") do f;TOML.print(f,r;sorted=true);end;push!(results,r)
    end
    fit_parameter_hash(initial)==before||error("protected initializer changed")
    open(joinpath(out,"exposure.csv"),"w") do f
        println(f,"slot,sample_exposure,cnn_view_exposure")
        for i in 1:512;println(f,join((i,exposures[i],2exposures[i]),","));end
    end
    open(joinpath(out,"summary.toml"),"w") do f
        TOML.print(f,Dict("results"=>results,"paired_updates"=>updates,"optimization_seconds"=>elapsed,"stop_reason"=>reason,"min_slot_exposure"=>minimum(exposures),"max_slot_exposure"=>maximum(exposures),"development_optimized"=>false,"heldout"=>0);sorted=true)
    end
    println("complete; real policy driving not yet evaluated");flush(stdout)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&reflection_main()
