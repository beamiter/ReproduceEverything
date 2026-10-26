include("run_carla_reflection_fit.jl")

function check_reflection(root)
    plan=TOML.parsefile(joinpath(root,"paths.toml"));summary=TOML.parsefile(joinpath(root,"fits","summary.toml"))
    updates=summary["paired_updates"];rows=_minimal_csv(joinpath(root,"fits","updates.csv"))
    length(rows)==2updates||error("paired update ledger mismatch")
    rng=MersenneTwister(plan["order_seed"]);expected=String[];exposure=zeros(Int,512)
    while length(expected)<updates
        order=randperm(rng,512)
        for at in 1:64:512
            length(expected)>=updates&&break
            ids=order[at:at+63];push!(expected,bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids))));exposure[ids].+=1
        end
    end
    for (i,r) in enumerate(rows)
        step=cld(i,2)
        parse(Int,r["update"])==step&&parse(Int,r["arm"])==mod1(i,2)&&r["slot_order_sha256"]==expected[step]||error("actual paired sampler changed")
        parse(Int,r["sample_exposure"])==64step&&parse(Int,r["cnn_view_exposure"])==128step||error("exposure ledger mismatch")
    end
    exposed=_minimal_csv(joinpath(root,"fits","exposure.csv"))
    for (i,r) in enumerate(exposed)
        parse(Int,r["slot"])==i&&parse(Int,r["sample_exposure"])==exposure[i]&&parse(Int,r["cnn_view_exposure"])==2exposure[i]||error("per-slot exposure mismatch")
    end
    checks=Dict{String,Any}[];batch_calls=0;single_calls=0
    for name in ("identity_control","reflection")
        file=joinpath(root,"fits",name,"diagnostic-policy.jls");filehash=bytes2hex(JuliaFunE2E.sha256(read(file)))
        checkpoint=deserialize(file);m=checkpoint["model"];before=fit_parameter_hash(m)
        checkpoint["optimizer_saved"]&&m.projected==(name=="reflection")||error("wrong candidate identity")
        deltas=Float64[];singles=Float64[]
        for role in ("train","development")
            d=reflection_data(plan["root"],role);pred=reflection_predict(m,d);batch_calls+=1
            saved=reshape(copy(reinterpret(Float32,read(joinpath(root,"fits",name,role*"-predictions.f32")))),2,:)
            delta=Float64(maximum(abs.(saved.-pred)));delta<=2e-6||error("frozen batch output mismatch");push!(deltas,delta)
            for i in (1,size(d.images,4))
                y=visual_actions(m,d.images[:,:,:,i:i],d.speeds[i:i],d.commands[:,i:i]);single_calls+=1
                delta=Float64(maximum(abs.(y[:,1].-saved[:,i])));delta<=2e-6||error("online one-frame versus offline batch mismatch");push!(singles,delta)
            end
        end
        fit_parameter_hash(m)==before&&bytes2hex(JuliaFunE2E.sha256(read(file)))==filehash||error("replay modified model")
        push!(checks,Dict("arm"=>name,"batch_max_deltas"=>deltas,"single_max_deltas"=>singles,"parameter_sha256"=>before,"file_sha256"=>filehash,"optimizer_present"=>true))
    end
    output=joinpath(root,"replay-proof.toml");ispath(output)&&error("preserve existing proof")
    open(output,"w") do io
        TOML.print(io,Dict("checks"=>checks,"sampler_hash_rows"=>length(rows),"paired_updates"=>updates,
            "unique_inputs_per_arm"=>552,"batch_forward_calls"=>batch_calls,"single_forward_calls"=>single_calls,
            "base_cnn_evaluations"=>2(batch_calls+single_calls),"gradient_calls"=>0,"optimizer_steps"=>0,
            "parameters_and_files_unchanged"=>true,"heldout"=>0,"new_simulation"=>0);sorted=true)
    end
    println("replayed all fixed inputs, paired sampler and per-slot exposure; no driving claim")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&check_reflection(only(ARGS))
