# Experimental readout only. The full ACT backbone and decoder stay frozen.
# Use the same observations and evaluation resets as the shared head.
isdefined(@__MODULE__, :calibrate_full) || include("calibrate_full.jl")
isdefined(@__MODULE__, :read_track) || include("traces.jl")

function fit_query_heads(train,ridge)
    n = size(train.h,2)
    n%100==0 && size(train.a)==(14,n) || throw(DimensionMismatch("Expected aligned chunks"))
    map(1:100) do t
        # Fit in actuator units, with an independent bias for each time slot.
        ACT.ridge_head(train.h[:,t:100:end],train.a[:,t:100:end],ridge)
    end
end

function decode_queries(heads,hidden)
    size(hidden,1)==512 && size(hidden,2)%100==0 && length(heads)==100 ||
        throw(DimensionMismatch("Expected complete 512 × 100 decoder blocks"))
    out = zeros(Float32,14,size(hidden,2))
    for (t,(w,b)) in enumerate(heads)
        out[:,t:100:end] .= w'*hidden[:,t:100:end] .+ b
    end
    out
end

function query_plan(policy,heads,rgb,q)
    _,h = ACT.predict(policy,rgb,ACT.normalized_state(policy,q),zeros(Float32,32))
    decode_queries(heads,h)
end

function query_episode(env,policy,heads,seed)
    reset!(env,seed)
    poses = [pose(env)]
    rewards = Int[]
    actions = Vector{Float32}[]
    held = 0
    for _ in 1:3
        chunk = query_plan(policy,heads,camera(env),state(env))
        for a in eachcol(chunk)
            push!(actions,a)
            push!(rewards,step!(env,a))
            push!(poses,pose(env))
            held = left_holds(env) ? held+1 : 0
        end
    end
    first_success = something(findfirst(==(4),rewards),0)
    summary = (;seed,steps=300,peak=maximum(rewards),total=sum(rewards),success=first_success>0,
               first_success,left_hold=held>=10,hold_steps=held)
    (;summary,actions,rewards,poses)
end

function query_ablation(dir;cached=nothing)
    file = joinpath(dir,"policy.zip")
    record = json(joinpath(dir,"readout.json"))
    bytes2hex(open(SHA.sha256,file)) == record.policy_sha || error("Unexpected policy digest")
    policy = load_full_policy(file)
    if isnothing(cached)
        train,valid = World() do env
            observation_cache(policy,env,1:record.demos),
            observation_cache(policy,env,1001:1000+record.validation_demos)
        end
    else
        (;train,valid) = cached
    end
    # Reproduce the shared baseline before comparing the alternate projection.
    @assert isapprox(head_mae(policy,train),record.best.train;atol=1e-5)
    @assert isapprox(head_mae(policy,valid),record.best.validation;atol=1e-5)
    function errors(h,d)
        delta = decode_queries(h,d.h) - d.a
        mean_abs = sum(abs,delta)/length(delta)
        stages = vec(sum(abs,reshape(delta,14,100,3,:),dims=(1,2,4)))/(length(delta)÷3)
        # The first phase ends above the grasp point.
        max_right = maximum(abs,delta[8:13,100:300:end])
        (;mean_abs,stages,max_right)
    end
    sweep = map(record.sweep) do row
        h = fit_query_heads(train,row.ridge)
        (;ridge=row.ridge,train=errors(h,train),validation=errors(h,valid))
    end
    best = argmin(r->r.validation.mean_abs,sweep)
    heads = fit_query_heads(train,best.ridge)
    out = mkpath(joinpath(dir,"query"))
    println(best)
    flush(stdout)
    episodes = NamedTuple[]
    mktempdir(out) do tmp
        World() do env
            ZipArchives.ZipWriter(joinpath(tmp,"trajectories.zip")) do z
                for seed in 9000:9011
                    r = query_episode(env,policy,heads,seed)
                    push!(episodes,r.summary)
                    ZipArchives.zip_newfile(z,entry("query",seed);compress=true)
                    write(z,trace(r))
                    println(r.summary)
                    flush(stdout)
                end
            end
        end
        result = (;policy_sha=record.policy_sha,parameters=100*513*14,sweep,best)
        for (name,data) in (("readout.json",result),("evaluation.json",episodes))
            open(joinpath(tmp,name),"w") do io
                JSON3.pretty(io,data)
                println(io)
            end
        end
        for name in ("trajectories.zip","readout.json","evaluation.json")
            mv(joinpath(tmp,name),joinpath(out,name);force=true)
        end
    end
    (;policy,heads,episodes)
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    query_ablation(only(ARGS))
end
