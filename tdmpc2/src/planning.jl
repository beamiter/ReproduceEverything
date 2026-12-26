"""TD-MPC2 evaluation settings for a 500-decision Control Suite episode."""
Base.@kwdef struct PlanConfig
    samples::Int = 512
    elites::Int = 64
    horizon::Int = 3
    iterations::Int = 6
    policy::Int = 24
    min_std::Float32 = 0.05f0
    max_std::Float32 = 2f0
    temperature::Float32 = 0.5f0
    discount::Float32 = 0.99f0
end

struct Planner
    task::ControlTask
    config::PlanConfig
    rng::Xoshiro
    previous::Matrix{Float32}
    function Planner(task::ControlTask,c=PlanConfig();seed=1)
        (0<=c.policy<c.samples && 1<=c.elites<=c.samples && c.horizon>0 && c.iterations>0 &&
         0<c.min_std<=c.max_std<Inf && 0<=c.temperature<Inf && 0<=c.discount<=1) ||
            throw(ArgumentError("Invalid MPPI configuration"))
        new(task,c,Xoshiro(seed),zeros(Float32,task.act,c.horizon))
    end
end

function estimate(m,t,z,actions,noise,discount,rng)
    returns = zeros(Float32,size(z,2))
    weight = 1f0
    for a in eachslice(actions;dims=3)
        returns .+= weight .* predict_reward(m,t,z,a)
        z = transition(m,t,z,a)
        weight *= discount
    end
    # The upstream critic average uses two distinct, uniformly sampled heads.
    x = conditioned(m,t,z,prior(m,t,z;noise))
    i,j = length(m.critics)==2 ? (1,2) : randperm(rng,length(m.critics))[1:2]
    q1 = decode_logits(mlp(m.critics[i],x))
    q2 = decode_logits(mlp(m.critics[j],x))
    @. returns += weight*(q1+q2)/2
    returns
end

# Supplying the draws explicitly also allows comparisons across RNG implementations.
function draws(p)
    c,r,d = p.config,p.rng,p.task.act
    (;policy=randn(r,Float32,d,c.policy,c.horizon),
      candidates=randn(r,Float32,d,c.samples-c.policy,c.horizon,c.iterations),
      terminal=randn(r,Float32,d,c.samples,c.iterations),
      gumbel=-log.(randexp(r,Float32,c.elites)))
end

"""Select an action by latent MPPI. Use a fresh planner per episode or t0=true to clear the warm start."""
function plan!(p::Planner,m::Model,obs::AbstractVector;t0=false,noise=draws(p),trace=nothing)
    c,t = p.config,p.task
    h,n,k,d = c.horizon,c.samples,c.policy,t.act
    z = encode(m,t,obs)
    actions = Array{Float32}(undef,d,n,h)
    if k>0
        future = repeat(z,1,k)
        for j in 1:h
            a = prior(m,t,future;noise=view(noise.policy,:,:,j))
            actions[:,1:k,j] .= a
            j<h && (future = transition(m,t,future,a))
        end
    end
    z = repeat(z,1,n)
    μ = zeros(Float32,d,h)
    t0 || (@views μ[:,1:end-1] .= p.previous[:,2:end])
    σ = fill(c.max_std,d,h)
    best = 0
    for i in 1:c.iterations
        for j in 1:h
            @views actions[:,k+1:end,j] .= clamp.(μ[:,j] .+ σ[:,j].*noise.candidates[:,:,j,i],-1f0,1f0)
        end
        values = estimate(m,t,z,actions,view(noise.terminal,:,:,i),c.discount,p.rng)
        replace!(values,NaN32=>0f0)
        idx = partialsortperm(values,1:c.elites;rev=true)
        isnothing(trace) || push!(trace,(;indices=copy(idx),values=copy(values)))
        scores = exp.(c.temperature .* (values[idx] .- values[idx[1]]))
        scores ./= sum(scores)
        mass = sum(scores)
        for j in 1:h, u in 1:d
            a = view(actions,u,idx,j)
            μ[u,j] = dot(scores,a)/mass
            v = sum(l->scores[l]*(a[l]-μ[u,j])^2,eachindex(scores))/mass
            σ[u,j] = clamp(sqrt(v),c.min_std,c.max_std)
        end
        if i==c.iterations
            best = idx[argmax(log.(scores) .+ noise.gumbel)]
        end
    end
    copyto!(p.previous,μ)
    actions[:,best,1]
end
