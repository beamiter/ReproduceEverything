include("run_carla_branch_fit.jl")

function check_branch_fit(root)
    out=joinpath(root,"replay-proof.toml");ispath(out)&&error("preserve proof")
    p=TOML.parsefile(joinpath(root,"paths.toml"));s=TOML.parsefile(joinpath(root,"fits","summary.toml"));updates=s["paired_updates"]
    rows=_minimal_csv(joinpath(root,"fits","updates.csv"));length(rows)==2updates||error("paired ledger length")
    rng=MersenneTwister(p["order_seed"]);exposure=zeros(Int,512);hashes=String[]
    while length(hashes)<updates
        order=randperm(rng,512)
        for at in 1:64:512
            length(hashes)>=updates&&break
            ids=order[at:at+63];push!(hashes,bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,ids))));exposure[ids].+=1
        end
    end
    for(i,r) in enumerate(rows)
        step=cld(i,2);parse(Int,r["update"])==step&&parse(Int,r["arm"])==mod1(i,2)&&r["slot_order_sha256"]==hashes[step]||error("sample order differs")
    end
    saved_exposure=_minimal_csv(joinpath(root,"fits","exposure.csv"))
    for(i,r) in enumerate(saved_exposure);parse(Int,r["slot"])==i&&parse(Int,r["sample_exposure"])==exposure[i]&&parse(Int,r["cnn_view_exposure"])==2exposure[i]||error("slot exposure differs");end
    records=Dict{String,Any}[];reference=Dict{String,Any}("same_updates"=>updates==800)
    previous=deserialize(joinpath(p["previous_projected_fit"],"diagnostic-policy.jls"))["model"]
    for name in ("mean_only","separate")
        path=joinpath(root,"fits",name,"diagnostic-policy.jls");filehash=bytes2hex(JuliaFunE2E.sha256(read(path)));checkpoint=deserialize(path);m=checkpoint["model"];before=fit_parameter_hash(m)
        m.projected&&checkpoint["supervision"]==name&&checkpoint["optimizer_saved"]||error("inference/arm identity")
        deltas=Float64[];singles=Float64[];old_deltas=Float64[]
        for role in ("train","development")
            d=reflection_data(p["root"],role);a,b=supervised_branches(m,d.images,d.speeds,d.commands);pred=reflection_predict(m,d)
            for(part,y) in (("original",a),("mirror",b),("composed",pred))
                saved=reshape(copy(reinterpret(Float32,read(joinpath(root,"fits",name,role*"-"*part*".f32")))),2,:)
                delta=Float64(maximum(abs.(y.-saved)));delta<=2e-6||error("saved branch/composition mismatch");push!(deltas,delta)
            end
            for i in (1,size(d.images,4))
                y=visual_actions(m,d.images[:,:,:,i:i],d.speeds[i:i],d.commands[:,i:i]);delta=Float64(maximum(abs.(y[:,1].-pred[:,i])));delta<=2e-6||error("single/batch inference mismatch");push!(singles,delta)
            end
            if name=="mean_only"&&updates==800
                old=reshape(copy(reinterpret(Float32,read(joinpath(p["previous_projected_fit"],role*"-predictions.f32")))),2,:)
                delta=Float64(maximum(abs.(old.-pred)));delta<=2e-6||error("mean-only reference does not reproduce");push!(old_deltas,delta)
            end
        end
        if name=="mean_only"
            reference["parameter_hash_equal"]=before==fit_parameter_hash(previous);reference["prediction_deltas"]=old_deltas
        end
        fit_parameter_hash(m)==before&&bytes2hex(JuliaFunE2E.sha256(read(path)))==filehash||error("replay mutated checkpoint")
        push!(records,Dict("arm"=>name,"branch_composition_deltas"=>deltas,"single_batch_deltas"=>singles,"parameter_sha256"=>before,"file_sha256"=>filehash,"unchanged"=>true))
    end
    open(out,"w") do io
        TOML.print(io,Dict("records"=>records,"previous_mean_only_reference"=>reference,"batch_hash_rows_verified"=>length(rows),"min_slot_exposure"=>minimum(exposure),"max_slot_exposure"=>maximum(exposure),
            "batch_policy_calls"=>4,"batch_branch_pair_calls"=>4,"single_policy_calls"=>8,"base_CNN_batch_calls"=>16,"base_CNN_single_calls"=>16,
            "gradients"=>0,"optimizer_steps"=>0,"CARLA"=>0,"heldout"=>0);sorted=true)
    end
    println("paired order, exposures, branch outputs, checkpoint roundtrip and previous control verified")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&check_branch_fit(only(ARGS))
