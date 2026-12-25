Base.@kwdef struct Config
    hidden::Tuple{Vararg{Int}} = (256, 256, 128)
    horizon::Int = 48
    window::Int = 8
    batch::Int = 64
    capacity::Int = 50_000
    actor_steps::Int = 2
    gamma::Float32 = 0.99f0
    rate::Float32 = 4f-4
    noise::Float32 = 0.1f0
    curriculum::Union{Nothing,CommandCurriculum} = nothing
end

struct Policy{M,P,S}
    model::M
    parameters::P
    state::S
end

mutable struct Trainer{R,W,P,E}
    task::SM.GenCoordTask
    terrain::Terrain
    config::Config
    envs::Vector{E}
    rng::R
    world::W
    policy::P
    replay::SM.ReplayBuffer
    actor_opt::MuonAdam
    world_opt::MuonAdam
    commands::Matrix{Float32}
    previous::Matrix{Float32}
    age::Vector{Int}
    penalty::Float32
    avg_length::Float32
    gain::Matrix{Float32}
    nominal::Vector{Tuple{Vector{Float64},Vector{Float64}}}
    elapsed::Int
end

function Trainer(envs, terrain; config=Config(), rng=MersenneTwister(1))
    c = config
    length(envs) >= 2 && iseven(length(envs)) || throw(ArgumentError("use pairs of noisy and deterministic simulators"))
    all(>(0), (c.horizon,c.window,c.batch,c.actor_steps,c.hidden...)) &&
        c.capacity >= c.window * length(envs) && 0f0 < c.gamma <= 1f0 &&
        0f0 < c.rate < Inf && 0f0 <= c.noise < Inf || throw(ArgumentError("invalid XSoma configuration"))
    task = first(envs).task
    n, k = task.joints, length(envs)
    n == 29 && !isnothing(task.skeleton) && length(task.skeleton.tracked_bodies) == length(LINKS) ||
        throw(ArgumentError("use XSoma.environment to load the G1 body order"))
    # World model sees root features, applied action, both foot clearances and gain factors.
    world = SM.Learner(rng, SM.mimic_mlp(10+3n+2+2, c.hidden, 2SM.delta_dim(task)), Optimisers.Adam(c.rate))
    model = SM.mimic_mlp(3n+13, c.hidden, n)
    params, state = Lux.setup(rng, model)
    policy = Policy(model, params, state)
    small_output!(params)
    small_output!(world.parameters)
    nominal = [(copy(env.stiffness),copy(env.damping)) for env in envs]
    t = Trainer(task, terrain, c, collect(envs), rng, world, policy,
        SM.ReplayBuffer(c.capacity, SM.state_dim(task), n, 7), MuonAdam(params), MuonAdam(world.parameters),
        command(rng, k), zeros(Float32,n,k), zeros(Int,k), 0.1f0, 0f0, ones(Float32,2,k), nominal, 0)
    for i in eachindex(envs)
        restart!(t,i)
    end
    return t
end

function initial_state(task, terrain, x, y)
    return vcat(Float32[x, y, 0.80f0 + height(terrain, x, y), 1, 0, 0, 0],
        task.neutral_position, zeros(Float32, 6+task.joints))
end

function restart!(t,i)
    env = t.envs[i]
    t.gain[:,i] .= 0.9f0 .+ 0.2f0 .* rand(t.rng, Float32, 2)
    env.stiffness .= t.nominal[i][1] .* t.gain[1,i]
    env.damping .= t.nominal[i][2] .* t.gain[2,i]
    t.previous[:,i] .= 0f0
    t.commands[:,i] .= vec(command(t.rng,1,t.config.curriculum,t.elapsed))
    t.age[i] = 0
    xy = 0.20f0 .* rand(t.rng,Float32,2) .- 0.10f0
    SM.reset!(env, initial_state(t.task,t.terrain,xy...))
end

policy_action(policy, task, x, prev, cmd, p=policy.parameters) =
    clamp.(SM.predict(policy.model, observe(task,x,prev,cmd), p, policy.state), -100f0, 100f0)
target(task, a) = task.neutral_position .+ 0.25f0 .* a
advance(cmd, dt) = vcat(cmd[1:4,:], cmd[5:5,:] .+ (2f0*Float32(pi)*dt) .* cmd[4:4,:])

function collect!(t::Trainer, steps)
    steps > 0 || throw(ArgumentError("steps must be positive"))
    k = length(t.envs)
    falls, n = 0, 0
    curriculum = t.config.curriculum
    switches, standing = 0, 0
    for _ in 1:steps
        x = hcat(SM.state.(t.envs)...)
        a = policy_action(t.policy, t.task, x, t.previous, t.commands)
        a[:,1:k÷2] .+= t.config.noise .* randn(t.rng,Float32,t.task.joints,k÷2)
        clamp!(a,-100f0,100f0)
        targets = target(t.task,a)
        after = hcat((SM.step!(env, targets[:,i]) for (i,env) in pairs(t.envs))...)
        done = geometry(t.task,t.terrain,after).done
        next_cmd = advance(t.commands,t.task.dt)
        t.elapsed += 1
        finished = Int[]
        for i in 1:k
            t.age[i] += 1
            isnothing(curriculum) || (standing += iszero(view(t.commands,1:3,i)))
            failed = done[i] == 1f0
            ended = failed || t.age[i] >= 1000
            SM.record!(t.replay, x[:,i], after[:,i], a[:,i], t.previous[:,i],
                vcat(t.commands[:,i],t.gain[:,i]), 1, t.age[i], ended; stream=i)
            n += 1
            if ended
                push!(finished,t.age[i])
                falls += failed
                restart!(t,i)
            else
                if isnothing(curriculum)
                    t.commands[:,i] .= t.age[i] % 500 == 0 ? vec(command(t.rng,1)) : next_cmd[:,i]
                else
                    switches += _switch_velocity!(t.rng,next_cmd,i,t.age[i],curriculum,t.elapsed)
                    t.commands[:,i] .= next_cmd[:,i]
                end
                t.previous[:,i] .= a[:,i]
            end
        end
        if !isempty(finished)
            w = min(1f0, Float32(length(finished)*4096/(1000k)))
            t.avg_length += w*(mean(finished)-t.avg_length)
        end
        t.penalty = clamp(t.penalty * (t.avg_length < 150 ? 0.99975f0 :
            t.avg_length > 750 ? 1.00025f0 : 1f0), 0f0, 1f0)
    end
    info = (; transitions=n, noisy=n÷2, deterministic=n÷2, falls)
    isnothing(curriculum) && return info
    return (; info..., switches, standing, t.elapsed, command_scale=command_scale(curriculum,t.elapsed))
end

function predict_step(t, x, a, geo, gains, params, predict)
    inputs = vcat(SM.state_features(t.task,x), a, geo.clearance, gains)
    delta = predict(t.world.model, inputs, params, t.world.state)
    return SM.integrate_corrected(t.task, x, delta)
end

function world_loss(t, batch, params)
    SM.dynamics_rollout_loss(t.task,batch.states) do x, i, _
        geo = geometry(t.task,t.terrain,x)
        predict_step(t,x,batch.actions[:,:,i],geo,batch.context[6:7,:,i],params,SM.predict)
    end
end

function imagine(t, starts, plan, params)
    x, a, gains = starts.state, starts.previous_action, starts.context[6:7,:]
    geo = geometry(t.task,t.terrain,x)
    weight, total = 1f0, 0f0
    for step in 1:t.config.horizon
        cmd = plan[:,:,step]
        previous = a
        a = policy_action(t.policy,t.task,x,previous,cmd,params)
        x = predict_step(t,x,a,geo,gains,t.world.parameters,SM.predict_frozen)
        geo = geometry(t.task,t.terrain,x)
        score = reward(t.task,x,geo,a,previous,cmd,t.penalty)
        total = total .+ weight .* score
        weight = weight .* t.config.gamma .* (1f0 .- geo.done)
    end
    return mean(total)
end

function train_iteration!(t::Trainer; collect_steps=4)
    info = collect!(t,collect_steps)
    c = t.config
    isempty(SM.sequence_pool(t.replay,c.window)) && return (; info, update=nothing)
    batch = SM.sample_sequences(t.rng,t.replay,c.window,c.batch)
    fit = Zygote.withgradient(p -> world_loss(t,batch,p), t.world.parameters)
    isfinite(fit.val) || throw(DomainError(fit.val, "nonfinite dynamics loss"))
    update!(t.world_opt,t.world.parameters,only(fit.grad),c.rate)
    metrics = map(1:c.actor_steps) do _
        starts = SM.sample_starts(t.rng,t.replay,c.batch)
        plan,switches = _command_plan(t.rng,starts,t.task.dt,c.horizon,c.curriculum,t.elapsed)
        actor = Zygote.withgradient(p -> -imagine(t,starts,plan,p), t.policy.parameters)
        isfinite(actor.val) || throw(DomainError(actor.val, "nonfinite return"))
        norm = update!(t.actor_opt,t.policy.parameters,only(actor.grad),c.rate; actor=true)
        record = (; imagined_return=-actor.val, actor_grad_norm=norm)
        isnothing(c.curriculum) ? record : (; record..., planned_switches=switches)
    end
    return (; info, update=(; wm_loss=fit.val, metrics, t.penalty))
end

function save_policy(path, policy::Policy)
    mkpath(dirname(abspath(path)))
    serialize(path, (; format=:xsoma_v1, policy))
    return path
end

function load_policy(path)
    data = deserialize(path)
    data.format == :xsoma_v1 && data.policy isa Policy || throw(ArgumentError("invalid XSoma policy"))
    return data.policy
end
