# julia -t 2 --project=. scripts/fit_recovery.jl runs/balance/gait-lqr.jls runs/recovery
# Optional third argument: load a fitted residual JSON instead of training.
using SuperVisualMimic, LinearAlgebra, Serialization, SHA, JSON3, Random
using Statistics: mean
const RecoverySVM = SuperVisualMimic

# Collect states after an actual stop. The gait is left unmodified here so
# the bank includes difficult restarts from before heading compensation.
function restart_samples!(s,policy,clip;seed=834127,episodes=36)
    clip.variant in 0:7 && first(commands_of(clip)) == 0 ||
        throw(ArgumentError("use a training clip that starts standing"))
    rng = Xoshiro(seed)
    samples = NamedTuple[]
    for _ in 1:episodes
        q,v = copy(clip.qpos),copy(clip.qvel)
        q[8:36] .+= 0.006*(2rand(rng,29).-1)
        v[1:2] .+= 0.09*(2rand(rng,2).-1)
        v[4:6] .+= 0.09*(2rand(rng,3).-1)
        # Preserve both duration draws of the original paired experiment
        # for reproducibility. Only the first duration is used here. Training
        # after the reset uses fixed horizons of 46 and 76 control steps.
        first_walk = rand(rng,125:475)
        rand(rng,125:475)
        reset!(policy)
        reset!(s,q,v)
        for t in -49:first_walk+100
            a = gait_action!(policy,Float32.(proprioception(s)),Int(0<t<=first_walk))
            apply!(s,a)
            q,v = sim_state(s)
            q[3] < 0.68 && break
        end
        if q[3]>0.68 && policy.index==0
            push!(samples,(;q,v,age=policy.base.age))
        end
    end
    isempty(samples) && error("no standing states after braking")
    samples
end

# Penalize departure from the original tracker during the first strides.
# Root pose is available only for the training loss and termination check.
function restart_cost!(s,p,offsets,state,horizon)
    reset!(s,state.q,state.v)
    reset!(p)
    p.base.age = state.age
    yaw = RecoverySVM._pelvis_yaw(state.q)
    cost = 0.
    for t in 1:horizon
        action = gait_action!(p,Float32.(proprioception(s)),1)
        RecoverySVM._restart_action!(action,p.base.standing.scale,offsets,t)
        apply!(s,action)
        q,_ = sim_state(s)
        if q[3]<0.64 || abs(q[5])>0.22 || abs(q[6])>0.23
            return cost + 0.4*(horizon-t+1)
        end
        d = RecoverySVM._lqr_reading(proprioception(s)) .- p.readings[:,p.index+1]
        turn = RecoverySVM._pelvis_yaw(q)-yaw
        abs(turn)>π && (turn=rem2pi(turn,RoundNearest))
        loss = 6sum(abs2,d[1:2]) + 0.006sum(abs2,d[3:5]) + 0.2sum(abs2,d[6:17]) +
               0.0001sum(abs2,d[35:46]) + 0.1*turn^2
        cost += (t<15 ? 0.25 : t<=35 ? 0.6 : 1.)*min(0.4,loss)
    end
    cost
end

function search_restart(sims,policy,samples;generations=32,seed=127,record=nothing)
    generations>=1 && length(samples)>=3 || throw(ArgumentError("need a generation and three starts"))
    !isempty(sims) && allunique(sims) && all(isopen,sims) ||
        throw(ArgumentError("use independent, open simulators"))
    policy.walk>76 || throw(ArgumentError("expected more than 76 nominal walking steps"))
    rng = Xoshiro(seed)
    scales = repeat([0.06,0.045,0.04,0.08,0.055,0.04],6)
    center = zeros(36)
    best = copy(center)
    cov = Matrix{Float64}(I,36,36)
    models = [deepcopy(policy) for _ in sims]
    for generation in 1:generations
        σ = 0.13+0.8*0.93^generation
        pop = center .+ σ.*(cholesky(Symmetric(cov)).L*randn(rng,36,16))
        pop[:,1] .= best
        pop[:,2] .= center
        ids = randperm(rng,length(samples))[1:3]
        scores = zeros(16)
        horizon = generation < 10 ? 46 : 76
        # One private simulator and tracker per task. Use identical starts
        # and deterministic ordering for candidates regardless of threading.
        @sync for (i,s) in enumerate(sims)
            Threads.@spawn for k in i:length(sims):16
                w = scales .* pop[:,k]
                costs = [restart_cost!(s,models[i],w,samples[j],horizon) for j in ids]
                scores[k] = 0.6*mean(costs)+0.4*maximum(costs)+0.0006sum(abs2,pop[:,k])
            end
        end
        winners = sortperm(scores)[1:4]
        best = pop[:,first(winners)]
        elite = pop[:,winners]
        dx = (elite.-center)./σ
        cov = 0.85cov+0.15*(dx*dx'/4)+0.005I
        center = 0.8vec(mean(elite;dims=2))+0.2best
        isnothing(record) || record((;generation,horizon,starts=ids,loss=minimum(scores),
                                      mean_loss=mean(scores)))
    end
    scales.*best
end

function fit_recovery(input,out,parameters=nothing;workers=min(Threads.nthreads(),4))
    workers>=1 || throw(ArgumentError("positive worker count required"))
    ispath(out) && (!isdir(out) || !isempty(readdir(out))) && error("choose an empty output directory")
    policy = deserialize(input)
    policy isa GaitLQRPolicy || throw(ArgumentError("expected a trusted GaitLQRPolicy checkpoint"))
    base_sha256 = bytes2hex(open(sha256,input))
    mkpath(out)
    if isnothing(parameters)
        dir = joinpath(RecoverySVM.asset_root(),"php_g1_npz_split","train")
        path = first(filter(p->startswith(basename(p),"low_step__forward") && endswith(p,".npz"),
                            readdir(dir;join=true)))
        sims = Simulator[]
        try
            for _ in 1:workers
                push!(sims,Simulator())
            end
            clip = load_clip(path,first(sims).meta;variant=0)
            samples = restart_samples!(first(sims),policy,clip)
            weights = open(joinpath(out,"metrics.jsonl"),"w") do io
                function record(row)
                    println(io,JSON3.write(row))
                    flush(io)
                end
                search_restart(sims,policy,samples;record)
            end
            data = (;base_sha256,weights,clip=clip.name,clip_sha256=bytes2hex(open(sha256,path)),
                variant=0,collection_seed=834127,search_seed=127,starts=length(samples))
        finally
            foreach(close,sims)
        end
    else
        data = JSON3.read(read(parameters);numbertype=Float64)
        data.base_sha256 == base_sha256 || throw(ArgumentError("base tracker SHA-256 mismatch"))
        weights = RecoverySVM._gait_vector(data,:weights,36)
    end
    model = RecoveryGait(policy,weights)
    write(joinpath(out,"parameters.json"),JSON3.write(data)*"\n")
    file = joinpath(out,"gait.jls")
    RecoverySVM._atomic_serialize(file,model)
    println(JSON3.write((;base_sha256,policy_sha256=bytes2hex(open(sha256,file)))))
    model
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 2:3 || error("usage: fit_recovery.jl trusted-gait-lqr.jls output-dir [parameters.json]")
    BLAS.set_num_threads(1)
    fit_recovery(ARGS...)
end
