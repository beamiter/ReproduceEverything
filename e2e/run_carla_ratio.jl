#!/usr/bin/env julia
include("run_carla_scale.jl")
function cyclic_ratio_indices(pool,count,epoch)
    [pool[mod((epoch-1)*count+i-1,length(pool))+1] for i in 1:count]
end
function ratio_order(epoch,rng,n,arm;log=nothing)
    n==128 && epoch>=1 && arm in (:control,:recovery3x) || throw(ArgumentError("frozen ratio sampler requires128"))
    permutation=randperm(rng,n)
    deck=arm===:control ? collect(1:128) : vcat(cyclic_ratio_indices(1:56,40,epoch),cyclic_ratio_indices(57:64,24,epoch),cyclic_ratio_indices(65:120,40,epoch),cyclic_ratio_indices(121:128,24,epoch))
    order=deck[permutation]
    if log!==nothing
        hash(x)=bytes2hex(JuliaFunE2E.sha256(reinterpret(UInt8,x)))
        println(log,join((epoch,hash(permutation),hash(order),count(i->i<=64,order),count(i->i in 57:64 || i in 121:128,order)),","))
    end
    order
end
function ratio_main(args=ARGS)
    if "--help" in args;println("Fixed unique128 sampling ratio: --teacher-data --dagger-data --checkpoint --manifest-dir --output; two local arms,no CARLA");return;end
    allowed=Set(["--teacher-data","--dagger-data","--checkpoint","--manifest-dir","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid ratio options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in allowed) || error("all ratio options required")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    root=option("--manifest-dir");rows=_minimal_csv(joinpath(root,"pool.csv"));devrows=_minimal_csv(joinpath(root,"development.csv"))
    length(rows)==128 && length(devrows)==96 || error("frozen pool dimensions")
    for (indices,side,driver) in [(1:56,"left","teacher"),(57:64,"left","learner"),(65:120,"right","teacher"),(121:128,"right","learner")]
        all(rows[i]["side"]==side && rows[i]["driver"]==driver && rows[i]["role"]=="train" for i in indices) || error("pool ordering or training role changed")
    end
    isempty(intersect(Set(r["episode"] for r in rows),Set(r["episode"] for r in devrows))) || error("episode leakage")
    data=load_control_dataset([option("--teacher-data"),option("--dagger-data")];target=:desired)
    train=scale_subset(data,rows);dev=scale_subset(data,devrows;split=:validation)
    inputoverlap=intersect(Set(scale_input_hash(train,i) for i in 1:128),Set(scale_input_hash(dev,i) for i in 1:96))
    rgb_overlap=intersect(Set(r["tensor_sha256"] for r in rows),Set(r["tensor_sha256"] for r in devrows))
    isempty(inputoverlap) && isempty(rgb_overlap) || error("input or RGB leakage")
    initial=deserialize(option("--checkpoint"))["model"]
    fit_parameter_hash(initial)=="113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294" || error("shared fresh initialization changed")
    mkpath(output);open(joinpath(output,"isolation.toml"),"w") do io;TOML.print(io,Dict("unique_train_images"=>128,"development_images"=>96,"input_overlap"=>0,"rgb_overlap"=>0,"episode_overlap"=>0);sorted=true);end
    results=Dict{String,Any}[]
    for arm in (:control,:recovery3x)
        folder=joinpath(output,string(arm));mkpath(folder)
        result=open(joinpath(folder,"sampling.csv"),"w") do log
            println(log,"epoch,slot_permutation_sha256,sample_order_sha256,left_draws,learner_draws")
            sampler=(epoch,rng,n)->ratio_order(epoch,rng,n,arm;log)
            scale_fit(initial,train,dev,rows,devrows,folder;maxupdates=800,maxseconds=180,epoch_order=sampler,stop_on_train_success=false)
        end
        push!(results,merge(result,Dict("arm"=>string(arm))))
        open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("results"=>results,"completed"=>length(results),"carla"=>0,"heldout"=>0);sorted=true);end
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && ratio_main()
