#!/usr/bin/env julia
# Run with --project=e2e. Checkpoints use Julia Serialization: load only your
# own trusted local files, with the same Julia/repository version.
using Random, Flux, TOML, Serialization
include("e2e_final.jl")
using .JuliaFunE2E

function option(args, name, default)
    at = findfirst(==(name),args)
    at === nothing && return default
    at < length(args) || error("$name needs a value")
    return args[at+1]
end

function toml_summary(summary)
    result = Dict{String,Any}()
    for (key,value) in pairs(summary)
        if value isa NamedTuple
            result[string(key)] = Dict(string(k)=>v for (k,v) in pairs(value) if v !== missing)
        elseif value !== missing
            result[string(key)] = value
        end
    end
    return result
end

function write_cases(path, results)
    open(path,"w") do io
        println(io,"id,task,seed,success,terminal,collision,road_departure,timeout,input_failure,policy_failure,steps,progress,final_distance,final_speed,rms_lateral_accel,max_jerk,max_steer_rate,latency_median_ms,latency_p95_ms")
        for r in results
            println(io,join((r.id,r.task,r.seed,r.success,r.terminal,r.collision,r.road_departure,
                r.timeout,r.input_failure,r.policy_failure,r.steps,r.progress,r.final_distance,r.final_speed,
                r.rms_lateral_accel,r.max_jerk,r.max_steer_rate,r.latency.median_ms,r.latency.p95_ms),","))
        end
    end
end

function main(args=ARGS)
    if "--help" in args
        println("Train/evaluate: julia --project=e2e e2e/run_offline.jl [--steps 1200] [--seed 20261021] [--output e2e/artifacts/offline]")
        println("Infer/evaluate saved policy: ... --checkpoint e2e/artifacts/offline/policy.jls [--output ...]")
        return
    end
    allowed = Set(["--steps","--seed","--output","--checkpoint"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("unknown or incomplete option; use --help")
    seed = parse(Int,option(args,"--seed","20261021"))
    steps = parse(Int,option(args,"--steps","1200"))
    steps > 0 || error("--steps must be positive")
    output = abspath(option(args,"--output",joinpath(@__DIR__,"artifacts","offline")))
    checkpoint = option(args,"--checkpoint",nothing)
    kinematics, limits = BicycleKinematics(), SafetyLimits()
    cases = synthetic_offline_scenarios(;split=:test,seed)
    mkpath(output)
    # Dense/Embedding constructors use the task RNG. Set it explicitly in this
    # executable; supplying a per-constructor rng alone does not seed all Flux layers.
    Random.seed!(seed)
    policy = checkpoint === nothing ? OfflineDrivingPolicy(;rng=MersenneTwister(seed)) :
        deserialize(checkpoint)["policy"]
    policy isa OfflineDrivingPolicy || error("checkpoint has no compatible OfflineDrivingPolicy")
    Flux.testmode!(policy)
    first_observation = merge(offline_observation(first(cases),first(cases).state0,1,kinematics.dt),
                              (;wheelbase=kinematics.wheelbase))
    policy(first_observation) # warm up the policy call separately from timed evaluation
    metadata = Dict{String,Any}("synthetic"=>true,"seed"=>seed,"julia"=>string(VERSION),
        "flux"=>string(pkgversion(Flux)),"dt"=>kinematics.dt,"wheelbase"=>kinematics.wheelbase,
        "input"=>"exact 2D geometry, route and goal; no images", "task"=>"independent research; no FSD equivalence",
        "test_ids"=>[s.id for s in cases],"latency_scope"=>"all policy calls retained after direct-forward warmup; can include remaining JIT/dispatch; excludes simulator validation, dynamics and envelope")
    if checkpoint === nothing
        untrained = deepcopy(policy)
        train_cases = reduce(vcat,[synthetic_offline_scenarios(;split=:train,seed=seed+i) for i in 0:5])
        data = offline_training_data(policy,train_cases;kinematics,limits,seed)
        losses = fit_offline_policy!(policy,data;steps)
        comparison = evaluate_paired(untrained,policy,cases;kinematics,limits,seed)
        metadata["baseline"] = toml_summary(comparison.baseline)
        metadata["candidate"] = toml_summary(comparison.candidate)
        metadata["training"] = Dict("steps"=>steps,"samples"=>length(data.observations),
            "case_ids"=>data.case_ids,"loss_first"=>first(losses),"loss_last"=>last(losses),
            "trained_parameters"=>"existing context_skip weight/bias only; all other heads frozen",
            "reference"=>toml_summary(data.reference_summary))
        write_cases(joinpath(output,"baseline.csv"),[p.baseline for p in comparison.pairs])
        write_cases(joinpath(output,"candidate.csv"),[p.candidate for p in comparison.pairs])
        open(joinpath(output,"loss.csv"),"w") do io
            println(io,"step,weighted_action_mse")
            for (i,l) in enumerate(losses)
                println(io,"$i,$l")
            end
        end
        serialize(joinpath(output,"policy.jls"),Dict("format"=>1,"policy"=>policy,"seed"=>seed))
        println("Weighted training MSE: ",first(losses)," -> ",last(losses))
        println("Untrained -> trained success: ",comparison.baseline.successes,"/",comparison.baseline.cases,
                " -> ",comparison.candidate.successes,"/",comparison.candidate.cases)
    else
        results = [run_closed_loop(policy,s;kinematics,limits,seed=seed+i) for (i,s) in enumerate(cases)]
        metadata["candidate"] = toml_summary(summarize_closed_loop(results))
        write_cases(joinpath(output,"candidate.csv"),results)
        metadata["checkpoint"] = abspath(checkpoint)
    end
    # This reference is a different policy and is never reported as learned-model performance.
    reference_offline_policy(first_observation)
    reference = [run_closed_loop(reference_offline_policy,s;kinematics,limits,seed=seed+i) for (i,s) in enumerate(cases)]
    metadata["geometric_reference"] = toml_summary(summarize_closed_loop(reference))
    write_cases(joinpath(output,"reference.csv"),reference)
    open(joinpath(output,"metrics.toml"),"w") do io
        TOML.print(io,metadata;sorted=true)
    end
    println("All-case reports: ",output)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
