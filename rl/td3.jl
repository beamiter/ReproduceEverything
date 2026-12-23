"""
    TD3Agent(actor, critic1, critic2; discount=0.99, tau=0.005, policy_delay=2,
             policy_noise=0.2, noise_clip=0.5, actor_lr=0.001, critic_lr=0.001)

Twin delayed DDPG for normalized continuous actions. Supply three independent
Flux networks. The actor returns raw scores (one row per action); TD3 applies
tanh. Each critic takes the vertical concatenation of states and actions and
returns one Q per column. Target networks start as exact independent copies.
"""
mutable struct TD3Agent{A,C,OA,OC}
    actor::A
    critics::C
    target_actor::A
    target_critics::C
    actor_opt::OA
    critic_opt::OC
    discount::Float32
    tau::Float32
    policy_delay::Int
    policy_noise::Float32
    noise_clip::Float32
    updates::Int
end

function _td3_noise(name, value)
    x = _finite_float32(name, value)
    !(value isa Bool) && value >= 0 || throw(ArgumentError("$name must be nonnegative"))
    return x
end

function TD3Agent(actor, critic1, critic2; discount=0.99, tau=0.005, policy_delay=2,
                  policy_noise=0.2, noise_clip=0.5, actor_lr=0.001, critic_lr=0.001)
    _check_disjoint(actor, critic1, critic2)
    gamma = _probability("discount", discount)
    rate = _positive_f32("tau", tau)
    tau <= 1 || throw(ArgumentError("tau must be in (0,1]"))
    delay = _positive_integer("policy_delay", policy_delay)
    noise = _td3_noise("policy_noise", policy_noise)
    clip = _td3_noise("noise_clip", noise_clip)
    critics = (critic1, critic2)
    actor_opt = Flux.setup(Flux.Adam(_positive_f32("actor_lr", actor_lr)), actor)
    critic_opt = Flux.setup(Flux.Adam(_positive_f32("critic_lr", critic_lr)), critics)
    return TD3Agent(actor, critics, deepcopy(actor), deepcopy(critics), actor_opt,
                    critic_opt, gamma, rate, delay, noise, clip, 0)
end

function _td3_policy(actor, states, width=nothing)
    raw = actor(states)
    raw isa AbstractMatrix && size(raw, 2) == size(states, 2) && !isempty(raw) ||
        throw(DimensionMismatch("actor must return an action × sample matrix"))
    isnothing(width) || size(raw, 1) == width ||
        throw(DimensionMismatch("actor and replay action counts differ"))
    all(isfinite, raw) || throw(ArgumentError("actor outputs must be finite"))
    return tanh.(raw)
end

"""Run the TD3 policy with optional Gaussian exploration noise, clipping actions to [-1,1]."""
function td3_action(agent::TD3Agent, states::AbstractMatrix; noise_std=0,
                    rng::AbstractRNG=Random.default_rng())
    sigma = _td3_noise("noise_std", noise_std)
    x = Matrix{Float32}(states)
    !isempty(x) && all(isfinite, x) || throw(ArgumentError("expected nonempty finite states"))
    u = _td3_policy(agent.actor, x)
    iszero(sigma) && return u
    return clamp.(u .+ sigma .* randn(rng, Float32, size(u)), -1f0, 1f0)
end

"""
    td3_targets(rewards, terminated, q1, q2; discount=0.99)

Back up the smaller critic value at each smoothed target action. Terminal
successors and all bootstrap values at discount zero are ignored.
"""
function td3_targets(rewards, terminated, q1, q2; discount=0.99)
    n = length(rewards)
    n > 0 || throw(ArgumentError("empty batch"))
    r = _rollout_field(rewards, (n,), "rewards")
    flags = _episode_flags("terminated", _rollout_field(terminated, (n,), "terminated"))
    a, b = _rollout_field(q1, (n,), "q1"), _rollout_field(q2, (n,), "q2")
    gamma = _probability("discount", discount)
    return map(1:n) do i
        v = _finite_float32("reward", r[i])
        (flags[i] || iszero(gamma)) && return v
        low = min(_finite_float32("q1", a[i]), _finite_float32("q2", b[i]))
        _finite_float32("TD3 target", v + gamma * low)
    end
end

function _td3_backup(agent, batch, rng)
    idx = batch.active
    isempty(idx) && return copy(batch.rewards)
    x = batch.next_states
    u = _td3_policy(agent.target_actor, x, size(batch.actions, 1))
    scale, limit = agent.policy_noise, agent.noise_clip
    if !iszero(scale) && !iszero(limit)
        noise = clamp.(scale .* randn(rng, Float32, size(u)), -limit, limit)
        u = clamp.(u .+ noise, -1f0, 1f0)
    end
    q1, q2 = map(c -> _critic_values(c, x, u), agent.target_critics)
    targets = copy(batch.rewards)
    targets[idx] = td3_targets(targets[idx], batch.terminated[idx], q1, q2;
                               discount=agent.discount)
    return targets
end

"""
    td3_update!(agent, states, actions, rewards, next_states, terminated; rng)

Update both critics using the clipped noisy target action. Every
`policy_delay` critic steps, optimize the actor against the updated first
critic and Polyak-average all three targets. Each input column is one
transition. The returned `actor_loss` is `nothing` on critic-only steps.
"""
function td3_update!(agent::TD3Agent, states, actions, rewards, next_states, terminated;
                     rng::AbstractRNG=Random.default_rng())
    batch = _continuous_batch(states, actions, rewards, next_states, terminated, agent.discount)
    x, u = batch.states, batch.actions
    targets = _td3_backup(agent, batch, rng)
    # Check action dimensions even on a critic-only, all-terminal batch.
    isempty(batch.active) && _td3_policy(agent.actor, x, size(u, 1))
    (_, loss1, loss2), grad = _rl_gradient(agent.critics) do critics
        a = mean(abs2, _critic_values(critics[1], x, u) .- targets)
        b = mean(abs2, _critic_values(critics[2], x, u) .- targets)
        (a + b, a, b)
    end
    Flux.update!(agent.critic_opt, agent.critics, grad)
    agent.updates += 1
    actor_loss = nothing
    if agent.updates % agent.policy_delay == 0
        actor_loss, actor_grad = _rl_gradient(agent.actor) do actor
            actions = _td3_policy(actor, x, size(u, 1))
            -mean(_critic_values(agent.critics[1], x, actions))
        end
        Flux.update!(agent.actor_opt, agent.actor, actor_grad)
        polyak_update!(agent.target_actor, agent.actor, agent.tau)
        polyak_update!(agent.target_critics, agent.critics, agent.tau)
    end
    return (;critic1_loss=loss1, critic2_loss=loss2, actor_loss, targets, updates=agent.updates)
end
