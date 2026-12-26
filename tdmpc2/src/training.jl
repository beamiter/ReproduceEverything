struct Experience
    obs::Matrix{Float32}
    actions::Matrix{Float32}
    rewards::Vector{Float32}
    terminal::Bool
end

"""Bounded replay of whole episodes. Eviction never leaves a partial trajectory."""
mutable struct SequenceReplay
    task::ControlTask
    capacity::Int
    episodes::Vector{Experience}
    cursor::Int
    function SequenceReplay(task::ControlTask; capacity::Int=100)
        capacity>0 || throw(ArgumentError("capacity must be positive"))
        new(task,capacity,Experience[],1)
    end
end

Base.length(r::SequenceReplay) = sum(ep->length(ep.rewards),r.episodes;init=0)

"""Store one episode with time along the columns and T+1 observations.
Mark an absorbing state with terminal=true. Control Suite timeouts truncate."""
function record!(r::SequenceReplay,obs::AbstractMatrix,actions::AbstractMatrix,
                 rewards::AbstractVector;terminal::Bool=false)
    n = length(rewards)
    n>0 && size(obs)==(r.task.obs,n+1) && size(actions)==(r.task.act,n) ||
        throw(DimensionMismatch("Expected T actions, T rewards and T+1 observations"))
    ep = Experience(Float32.(obs),Float32.(actions),Float32.(rewards),terminal)
    all(isfinite,ep.obs) && all(isfinite,ep.rewards) && all(x->-1<=x<=1,ep.actions) ||
        throw(ArgumentError("Invalid episode values"))
    if length(r.episodes)<r.capacity
        push!(r.episodes,ep)
    else
        r.episodes[r.cursor] = ep
    end
    r.cursor = mod1(r.cursor+1,r.capacity)
    r
end

"""Draw contiguous sequences uniformly over all valid start positions."""
function sample_batch(rng::AbstractRNG,r::SequenceReplay,batch::Int,horizon::Int)
    batch>0 && horizon>0 || throw(ArgumentError("Positive batch and horizon required"))
    stops = cumsum([max(0,length(ep.rewards)-horizon+1) for ep in r.episodes])
    !isempty(stops) && last(stops)>0 || throw(ArgumentError("No sequences of length $horizon"))
    obs = Array{Float32}(undef,r.task.obs,batch,horizon+1)
    actions = Array{Float32}(undef,r.task.act,batch,horizon)
    rewards = Matrix{Float32}(undef,batch,horizon)
    terminal = falses(batch,horizon)
    @views for i in 1:batch
        pos = rand(rng,1:last(stops))
        idx = searchsortedfirst(stops,pos)
        ep = r.episodes[idx]
        start = idx==1 ? pos : pos-stops[idx-1]
        laststep = start+horizon-1
        obs[:,i,:] .= ep.obs[:,start:laststep+1]
        actions[:,i,:] .= ep.actions[:,start:laststep]
        rewards[i,:] .= ep.rewards[start:laststep]
        terminal[i,end] = ep.terminal && laststep==length(ep.rewards)
    end
    (;obs,actions,rewards,terminal)
end

"""Single-task online training state, including independent replay and collection RNGs."""
mutable struct Trainer
    learner::Learner
    replay::SequenceReplay
    rng::Xoshiro
    sampler::Xoshiro
    seed::Int
    episodes::Int
    decisions::Int
end
function Trainer(t::ControlTask;seed::Int=1,capacity::Int=100,kwargs...)
    0<=seed<=typemax(UInt32) || throw(ArgumentError("Invalid seed"))
    Trainer(Learner(t;seed,kwargs...),SequenceReplay(t;capacity),Xoshiro(seed+1),
            Xoshiro(seed+2),seed,0,0)
end

function replay_update!(s::Trainer,batch,horizon)
    b = sample_batch(s.sampler,s.replay,batch,horizon)
    stats = update!(s.learner,b.obs,b.actions,b.rewards;terminal=b.terminal)
    all(isfinite,stats) || error("Nonfinite training statistics")
    stats
end

"""
    train_episode!(trainer; steps=500, warmup=1, updates=steps, batch=32, horizon=3,
                   config=nothing, exploration=0.25f0)

Collect a fresh episode, then optimize on replay. Warmup counts uniformly random
episodes. Later actions use the policy prior or MPPI and Gaussian exploration.
The 500-step time limit and shorter collection windows both preserve bootstrap.
"""
function train_episode!(s::Trainer; steps::Int=500, warmup::Int=1, updates::Int=steps,
                        batch::Int=32,horizon::Int=3,config::Union{Nothing,PlanConfig}=nothing,
                        exploration=0.25f0)
    1<=horizon<=steps<=500 && 0<=warmup && 0<=updates && batch>=1 &&
        0<=exploration<=2 || throw(ArgumentError("Invalid training configuration"))
    l = s.learner
    t = l.task
    seed = s.seed+s.episodes
    uniform = s.episodes<warmup
    planner = uniform || isnothing(config) ? nothing : Planner(t,config;seed=rand(s.rng,UInt32))
    obs = zeros(Float32,t.obs,steps+1)
    actions = zeros(Float32,t.act,steps)
    rewards = zeros(Float64,steps)
    w = World(t;seed)
    try
        obs[:,1] .= observe(w)
        for i in 1:steps
            x = view(obs,:,i)
            if uniform
                a = 2f0 .* rand(s.rng,Float32,t.act) .- 1f0
            else
                a = if isnothing(planner)
                    vec(prior(l.model,t,encode(l.model,t,x);noise=randn(s.rng,Float32,t.act,1)))
                else
                    plan!(planner,l.model,x;t0=i==1)
                end
                a .= clamp.(a .+ Float32(exploration).*randn(s.rng,Float32,t.act),-1f0,1f0)
            end
            next,rewards[i] = step!(w,a)
            obs[:,i+1] .= next
            actions[:,i] .= a
        end
    finally
        close(w)
    end
    record!(s.replay,obs,actions,rewards)
    s.episodes += 1
    s.decisions += steps
    stats = nothing
    for _ in 1:updates
        stats = replay_update!(s,batch,horizon)
    end
    (;episode=s.episodes,seed,decisions=s.decisions,updates=l.steps,
      behavior=uniform ? "random" : isnothing(planner) ? "prior" : "mppi",
      score=sum(rewards),stats)
end

function _atomic_write(f,path)
    dir = mkpath(dirname(abspath(path)))
    mktempdir(dir) do tmp
        staged = joinpath(tmp,"data")
        open(f,staged,"w")
        mv(staged,path;force=true)
    end
    path
end

"""Save trusted local Julia training state, including the replay buffer and Adam moments."""
function save_training(path,s::Trainer)
    _atomic_write(path) do io
        Serialization.serialize(io,(:tdmpc2_v1,s))
    end
end

"""Resume a locally produced snapshot. Never deserialize untrusted files."""
function load_training(path)
    tag,state = Serialization.deserialize(path)
    tag==:tdmpc2_v1 && state isa Trainer || error("Unsupported training snapshot")
    state
end

# Portable learned-policy files use a short numeric header and float arrays.
# No Julia deserialization or executable metadata is needed for inference.
function _model_data(f,m)
    for layer in (_world_layers(m)...,m.actor...), a in _tensors(layer)
        f(a)
    end
end

function save_policy(path,l::Learner)
    m = l.model
    all(layer->size(layer.weight,2)<=1024,m.encoder) || error("Maximum export width is 1024")
    io = IOBuffer()
    write(io,"TDMJL001")
    for d in (l.task.id,size(m.encoder[1].weight,2),size(m.encoder[2].weight,2))
        write(io,htol(UInt32(d)))
    end
    _model_data(m) do a
        all(isfinite,a) || throw(ArgumentError("Cannot export nonfinite parameters"))
        write(io,htol.(reinterpret(UInt32,a)))
    end
    data = take!(io)
    _atomic_write(path) do file
        write(file,data,SHA.sha256(data))
    end
end

function load_policy(path)
    data = read(path)
    length(data)>52 && SHA.sha256(view(data,1:length(data)-32))==data[end-31:end] ||
        error("Invalid learned policy checksum")
    io = IOBuffer(data)
    read(io,8)==codeunits("TDMJL001") || error("Unknown policy format")
    id,h,d = ntuple(_->Int(ltoh(read(io,UInt32))),3)
    1<=id<=length(TASKS) && 2<=h<=1024 && 8<=d<=1024 && d%8==0 ||
        error("Invalid model dimensions")
    m = Learner(ControlTask(TASKS[id]);hidden=h,latent=d).model
    _model_data(m) do a
        raw = reinterpret(UInt32,a)
        read!(io,raw)
        raw .= ltoh.(raw)
        all(isfinite,a) || error("Invalid model parameters")
    end
    bytesavailable(io)==32 || error("Extra policy data")
    m
end
