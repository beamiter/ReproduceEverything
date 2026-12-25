# Independent deterministic policies, centralized critics. A tuple keeps
# each agent's local observation and action widths independent.
function _maddpg_group(group, n, label)
    group isa Tuple && length(group) == n && n > 0 ||
        throw(DimensionMismatch("$label must be a nonempty tuple with one entry per agent"))
end

function _maddpg_matrix(x, batch, label; active=true)
    x isa AbstractMatrix{<:Real} && size(x,2) == batch && !isempty(x) ||
        throw(DimensionMismatch("$label must have one nonempty column per sample"))
    Base.require_one_based_indexing(x)
    active && !all(isfinite,x) && throw(ArgumentError("$label must be finite"))
end

function _maddpg_actions(actions, batch)
    _maddpg_group(actions,length(actions),"actions")
    for u in actions
        _maddpg_matrix(u,batch,"actions")
        all(x -> -1 <= x <= 1,u) || throw(ArgumentError("actions must lie in [-1,1]"))
    end
end

"""
    maddpg_actions(actors, observations; noise_std=0, rng=Random.default_rng())

Return one action matrix per agent, in tuple order. Each actor sees only
its own feature × batch matrix and produces raw action scores. Apply tanh,
optionally add independent Gaussian exploration noise and clip to [-1,1].
"""
function maddpg_actions(actors, observations; noise_std=0, rng::AbstractRNG=Random.default_rng())
    _maddpg_group(actors,length(actors),"actors")
    _maddpg_group(observations,length(actors),"observations")
    sigma = _td3_noise("noise_std",noise_std)
    batch = size(first(observations),2)
    return map(actors, observations) do actor, x
        _maddpg_matrix(x,batch,"observations")
        u = _td3_policy(actor,x)
        iszero(sigma) ? u : clamp.(u .+ sigma .* randn(rng,Float32,size(u)), -1f0, 1f0)
    end
end

"""
    maddpg_targets(target, rewards, next_observations, next_states, terminated; discount=0.99)

One-step MADDPG targets, shape agents × batch. Each target critic uses
the same joint action from the independent target policies, and its own
reward. Teams have fixed membership and a shared episode boundary.
Terminal and zero-discount samples never enter the successor networks.
"""
function maddpg_targets(target, rewards, next_observations, next_states, terminated;
                        discount::Real=0.99)
    n = length(target.actors)
    _maddpg_group(target.actors,n,"target actors")
    _maddpg_group(target.critics,n,"target critics")
    _maddpg_group(next_observations,n,"next observations")
    rewards isa AbstractMatrix{<:Real} && size(rewards,1) == n && !isempty(rewards) ||
        throw(DimensionMismatch("rewards must have shape agents × batch"))
    Base.require_one_based_indexing(rewards)
    batch = size(rewards,2)
    _maddpg_matrix(next_states,batch,"next states"; active=false)
    for x in next_observations
        _maddpg_matrix(x,batch,"next observations"; active=false)
    end
    flags = _episode_flags("terminated",_rollout_field(terminated,(batch,),"terminated"))
    gamma = _probability("discount",discount)
    active = iszero(gamma) ? Int[] : findall(!,flags)
    y = map(r -> _finite_float32("reward",r), rewards)
    isempty(active) && return y
    s = next_states[:,active]
    _maddpg_matrix(s,length(active),"active next states")
    obs = map(x -> x[:,active], next_observations)
    joint = vcat(maddpg_actions(target.actors,obs)...)
    for i in 1:n
        q = _critic_values(target.critics[i],s,joint)
        for (j,k) in enumerate(active)
            y[i,k] = _finite_float32("MADDPG target", y[i,k] + Float64(gamma)*q[j])
        end
    end
    return y
end

"""
    maddpg_actor_loss(actor, critic, i, observation, states, actions)

Negative mean centralized Q for agent i. Pass just i's local observation
matrix, the global state matrix and the complete tuple of replay actions.
Replace only i's action by its policy output, holding all other logged
actions fixed. Differentiate with respect to the actor alone.
"""
function maddpg_actor_loss(actor, critic, i::Integer, observation, states, actions)
    batch = size(states,2)
    _maddpg_matrix(states,batch,"states")
    _maddpg_matrix(observation,batch,"observation")
    _maddpg_actions(actions,batch)
    i isa Bool && throw(ArgumentError("expected an agent index"))
    checkbounds(1:length(actions), i)
    u = _td3_policy(actor,observation,size(actions[i],1))
    joint = ntuple(j -> j == i ? u : Flux.Zygote.dropgrad(actions[j]),length(actions))
    return -mean(Float64.(_critic_values(critic,states,vcat(joint...))))
end

"""
    maddpg_update!(model, target, opt, observations, states, actions, rewards,
                   next_observations, next_states, terminated; discount=0.99, tau=0.005)

One simultaneous CPU MADDPG step. Use independent deterministic, columnwise
networks in `model=(actors=(a1,a2,...), critics=(q1,q2,...))`, a deep copy
as target and `opt=Flux.setup(optimizer,model)`. Supply aligned tuples of
local observations and normalized actions, global states (features × batch),
rewards (agents × batch), and one termination flag per team sample. Each
critic maps [global state; action 1; ...; action N] to one scalar per column.

Compute all gradients at the same pre-update parameters. Each critic fits
its fixed target by half mean squared error. Each actor maximizes its own
critic against the other agents' logged actions. Polyak-average both sets
of target networks after the optimizer step. Return per-agent loss tuples
and the matrix of pre-update targets.
"""
function maddpg_update!(model, target, opt, observations, states, actions, rewards,
                        next_observations, next_states, terminated;
                        discount::Real=0.99, tau::Real=0.005)
    rate = _positive_f32("tau",tau)
    tau <= 1 || throw(ArgumentError("tau must be in (0,1]"))
    n = length(model.actors)
    for group in (model.actors, model.critics, target.actors, target.critics,
                  observations, next_observations, actions)
        _maddpg_group(group,n,"model and replay inputs")
    end
    _check_disjoint(model.actors...,model.critics...,target.actors...,target.critics...)
    _offline_pair(model,target)
    batch = size(states,2)
    _maddpg_matrix(states,batch,"states")
    _maddpg_actions(actions,batch)
    size(states) == size(next_states) || throw(DimensionMismatch("global state shapes differ"))
    for i in 1:n
        _maddpg_matrix(observations[i],batch,"observations")
        size(observations[i]) == size(next_observations[i]) ||
            throw(DimensionMismatch("local observation shapes differ"))
    end
    y = maddpg_targets(target,rewards,next_observations,next_states,terminated; discount)
    joint = vcat(actions...)
    critics = ntuple(n) do i
        _rl_gradient(model.critics[i]) do critic
            q = _critic_values(critic,states,joint)
            0.5 * mean(abs2, Float64.(q) .- y[i,:])
        end
    end
    actors = ntuple(n) do i
        _rl_gradient(model.actors[i]) do actor
            maddpg_actor_loss(actor,model.critics[i],i,observations[i],states,actions)
        end
    end
    grads = (actors=map(last,actors), critics=map(last,critics))
    Flux.update!(opt,model,grads)
    polyak_update!(target,model,rate)
    return (;actor_losses=map(first,actors), critic_losses=map(first,critics), targets=y)
end
