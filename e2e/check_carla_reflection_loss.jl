include("run_carla_reflection_fit.jl")

function audit_reflection_loss(root)
    out=joinpath(root,"loss-path-proof.toml");ispath(out)&&error("preserve proof")
    p=TOML.parsefile(joinpath(root,"paths.toml"));old=TOML.parsefile(joinpath(p["previous_fit"],"summary.toml"));results=Dict{String,Any}[]
    for (i,name) in enumerate(("identity_control","reflection"))
        path=p["checkpoints"][i+1];hash=bytes2hex(JuliaFunE2E.sha256(read(path)));m=deserialize(path)["model"]
        for role in ("train","development")
            d=reflection_data(p["data"],role);n=size(d.images,4)
            saved=reshape(copy(reinterpret(Float32,read(joinpath(p["previous_fit"],name,role*"-predictions.f32")))),2,n)
            # Independent explicit reduction; no gradient or optimizer is constructed.
            independent=sum((saved[1,j]-d.labels[1,j])^2+(.2f0*(saved[2,j]-d.labels[2,j]))^2 for j in 1:n)/(2n)
            production=reflection_loss(m,d.images,d.speeds,d.labels,d.commands)
            recorded=old["results"][i]["final"][role]["overall"]["loss"]
            abs(production-recorded)<=1e-8&&abs(production-independent)<=1e-8||error("training/inference loss path differs")
            push!(results,Dict("model"=>name,"role"=>role,"production_loss"=>Float64(production),"saved_training_loss"=>recorded,"independent_loss"=>Float64(independent),
                "saved_loss_delta"=>Float64(abs(production-recorded)),"independent_loss_delta"=>Float64(abs(production-independent))))
        end
        bytes2hex(JuliaFunE2E.sha256(read(path)))==hash||error("loss check changed checkpoint")
    end
    open(out,"w") do io
        TOML.print(io,Dict("results"=>results,"additional_base_CNN_batch_calls"=>8,"additional_sample_CNN_evaluations"=>2208,
            "combined_base_CNN_batch_calls"=>60,"gradients"=>0,"optimizer_steps"=>0,"CARLA_runs"=>0);sorted=true)
    end
    println("frozen training loss versus saved inference outputs verified; no gradients or updates")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&audit_reflection_loss(only(ARGS))
