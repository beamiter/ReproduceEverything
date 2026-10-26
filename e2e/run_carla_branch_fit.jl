include("run_carla_reflection_fit.jl")
include("branch_supervision.jl")

function supervision_step!(model,opt,data,ids,kind)
    x=data.images[:,:,:,ids];v=data.speeds[ids];c=data.commands[:,ids];y=data.labels[:,ids]
    loss,g=Flux.withgradient(m->supervision_loss(m,x,v,y,c,kind),model)
    isfinite(loss)&&all(isfinite,fit_parameter_vector(g[1]))||error("CPU gradient contract failed; stop")
    cnn=Float64(norm(g[1].base.encoder.layers[1].weight));Flux.update!(opt,model,g[1])
    (;loss=Float64(loss),cnn)
end
function branch_fit_main(args=ARGS)
    length(args)==4&&args[1]=="--plan"&&args[3]=="--output"||error("--plan --output required")
    p=TOML.parsefile(args[2]);out=abspath(args[4]);ispath(out)&&error("no restart or repeated fitting")
    for(f,h) in zip(p["input_paths"],p["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(f)))==h||error("frozen input changed");end
    p["max_updates"]==800&&p["max_shared_seconds"]==180&&p["order_seed"]==1731001||error("fixed budget/order required")
    train=reflection_data(p["root"],"train");dev=reflection_data(p["root"],"development")
    size(train.images,4)==512&&size(dev.images,4)==40||error("frozen 512/40 required")
    isempty(intersect(Set(r["episode"] for r in train.rows),Set(r["episode"] for r in dev.rows)))||error("episode leakage")
    isempty(intersect(Set(r["current_tensor_sha256"] for r in train.rows),Set(r["current_tensor_sha256"] for r in dev.rows)))||error("input leakage")
    initial=deserialize(p["checkpoint"])["model"];before=fit_parameter_hash(initial)
    models=[ReflectionDrivingPolicy(deepcopy(initial),true) for _ in 1:2]
    all(m->fit_parameter_hash(m)==before&&all(x->x isa Array,Flux.trainables(m)),models)||error("initialization or CPU contract")
    models[1].base.encoder[1].weight!==models[2].base.encoder[1].weight||error("shared weights")
    opts=[Flux.setup(Flux.Adam(.0003f0),m) for m in models];kinds=[:mean_only,:separate]
    initial_scores=[Dict(role=>first(supervision_metrics(m,d)) for(role,d) in (("train",train),("development",dev))) for m in models]
    initial_scores[1]==initial_scores[2]||error("initial function differs")
    mkpath(out);rng=MersenneTwister(p["order_seed"]);updates=0;exposures=zeros(Int,512);firstnorm=zeros(2);reason="update_budget"
    started=time()
    open(joinpath(out,"updates.csv"),"w") do log
        println(log,"update,arm,loss,cnn_gradient_norm,slot_order_sha256,sample_exposure,cnn_view_exposure")
        for epoch in 1:100
            order=randperm(rng,512)
            for at in 1:64:512
                if time()-started>=180;reason="shared_time_budget";break;end
                ids=order[at:at+63];hash=bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids)))
                for arm in 1:2
                    z=supervision_step!(models[arm],opts[arm],train,ids,kinds[arm]);updates==0&&(firstnorm[arm]=z.cnn)
                    println(log,join((updates+1,arm,z.loss,z.cnn,hash,64(updates+1),128(updates+1)),","))
                end
                exposures[ids].+=1;updates+=1;flush(log)
                updates%100==0&&(println("paired_updates=",updates);flush(stdout))
                updates>=800&&break
            end
            (reason=="shared_time_budget"||updates>=800)&&break
        end
    end
    elapsed=time()-started;results=Dict{String,Any}[]
    for (arm,name) in enumerate(("mean_only","separate"))
        model=models[arm];folder=joinpath(out,name);mkpath(folder);final=Dict{String,Any}()
        for (role,d) in (("train",train),("development",dev))
            metric,pred,a,b=supervision_metrics(model,d);final[role]=metric
            for (part,x) in (("composed",pred),("original",a),("mirror",b));write(joinpath(folder,role*"-"*part*".f32"),reinterpret(UInt8,vec(x)));end
        end
        change=Float64(norm(model.base.encoder[1].weight.-initial.encoder[1].weight))
        firstnorm[arm]>0&&change>0||error("encoder did not train")
        file=joinpath(folder,"diagnostic-policy.jls");serialize(file,Dict("model"=>model,"optimizer"=>opts[arm],"optimizer_saved"=>true,"backend"=>"carla-reflection-v1","supervision"=>name,"diagnostic_only"=>true,"format"=>1))
        restored=deserialize(file)["model"];Flux.testmode!(restored)
        fit_parameter_hash(restored)==fit_parameter_hash(model)||error("checkpoint parameter mismatch")
        for (role,d) in (("train",train),("development",dev))
            saved=reshape(copy(reinterpret(Float32,read(joinpath(folder,role*"-composed.f32")))),2,:)
            reflection_predict(restored,d)==saved||error("checkpoint/mode output discrepancy")
        end
        r=Dict("arm"=>name,"updates"=>updates,"sample_exposure"=>sum(exposures),"cnn_view_exposure"=>2sum(exposures),"initial_parameter_sha256"=>before,
            "final_parameter_sha256"=>fit_parameter_hash(model),"first_cnn_gradient_norm"=>firstnorm[arm],"cnn_parameter_change"=>change,"initial"=>initial_scores[arm],"final"=>final,
            "checkpoint_roundtrip"=>true,"optimizer_saved"=>true,"inference_projection"=>true,"parameters"=>sum(length,Flux.trainables(model)))
        open(joinpath(folder,"result.toml"),"w") do f;TOML.print(f,r;sorted=true);end;push!(results,r)
    end
    fit_parameter_hash(initial)==before||error("initializer changed")
    open(joinpath(out,"exposure.csv"),"w") do f
        println(f,"slot,sample_exposure,cnn_view_exposure")
        for i in 1:512;println(f,join((i,exposures[i],2exposures[i]),","));end
    end
    open(joinpath(out,"summary.toml"),"w") do f
        TOML.print(f,Dict("results"=>results,"paired_updates"=>updates,"optimization_seconds"=>elapsed,"stop_reason"=>reason,"min_slot_exposure"=>minimum(exposures),"max_slot_exposure"=>maximum(exposures),"same_initial_function"=>true,"development_optimized"=>false,"heldout"=>0,"CARLA"=>0);sorted=true)
    end
    println("complete; no automatic CARLA or additional fitting");flush(stdout)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&branch_fit_main()
