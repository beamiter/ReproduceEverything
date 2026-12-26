# Fit a shared action head on training data, with no change to the ACT inference graph.
include("train_full.jl")
const ACT = BimanualACT

function observation_cache(p,env,indices)
    h = Matrix{Float32}(undef,512,300length(indices))
    a = Matrix{Float32}(undef,14,size(h,2))
    for (i,idx) in enumerate(indices)
        for (j,r) in enumerate(examples(env,idx))
            _,hidden = ACT.predict(p,r.rgb,ACT.normalized_state(p,r.q),zeros(Float32,32))
            k = (i-1)*300 + (j-1)*100
            h[:,k+1:k+100] .= hidden
            a[:,k+1:k+100] .= r.chunk
        end
        println("Encoded demo ",idx)
        flush(stdout)
    end
    (;h,a)
end

function head_mae(policy,data)
    a = ACT.dense(policy,"action_head",data.h)
    a .*= policy.stats["action.std"]
    a .+= policy.stats["action.mean"]
    sum(abs,a .- data.a)/length(a)
end

function calibrate_full(dir; cache=false)
    # Only load trusted local training checkpoints.
    ckpt = Serialization.deserialize(joinpath(dir,"full.jls"))
    (;config,policy) = ckpt
    get(config,:normalized,false) && config.mujoco=="3.3.7" && ACT.library()==ACT.LIB ||
        error("Use --normalized with the default simulation backend")
    demonstration_sha(config.demos)==config.data_sha || error("Training demonstrations changed")
    train,valid = World() do env
        observation_cache(policy,env,1:config.demos),
        observation_cache(policy,env,1001:1000+config.validation)
    end
    cache && Serialization.serialize(joinpath(dir,"features.jls"),(;train,valid))
    before = head_mae(policy,valid)
    isapprox(before,last(ckpt.metrics).mae;atol=1e-5) || error("Changed validation observations")
    # Tune regularization on held-out demonstrations, never on rollout scores.
    sweep = map((1.0,1e-2,1e-4,1e-6,1e-8)) do ridge
        fit_full_head!(policy,train.h,train.a;ridge)
        (;ridge,train=head_mae(policy,train),validation=head_mae(policy,valid))
    end
    best = argmin(row->row.validation,sweep)
    fit_full_head!(policy,train.h,train.a;ridge=best.ridge)
    file = save_full_policy(joinpath(dir,"policy.zip"),policy)
    deployed = load_full_policy(file)
    @assert policy.w == deployed.w && policy.stats == deployed.stats
    record = (;demos=config.demos,validation_demos=config.validation,before,sweep,best,
               policy_sha=bytes2hex(open(SHA.sha256,file)))
    open(joinpath(dir,"readout.json"),"w") do io
        JSON3.pretty(io,record)
        println(io)
    end
    println(record)
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    calibrate_full(only(ARGS))
end
