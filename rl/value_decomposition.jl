# Feedforward centralized training with decentralized execution.
"""Parameter-free additive team value, one sum per batch column."""
struct VDNMixer end

function _team_columns(q, states)
    q isa AbstractMatrix{<:Real} && !isempty(q) &&
        states isa AbstractMatrix{<:Real} && !isempty(states) && size(q,2) == size(states,2) ||
        throw(DimensionMismatch("expected agent values and global states with equal batch widths"))
    all(isfinite, q) && all(isfinite, states) ||
        throw(ArgumentError("agent values and global states must be finite"))
end

function (::VDNMixer)(q, states)
    _team_columns(q, states)
    return vec(sum(q; dims=1))
end

"""
    QMIXMixer(n_agents, state_dim; hidden_dim=16, rng=Random.default_rng())

Mix selected local values (agents × batch) using the global state
(state_dim × batch). State-dependent softplus weights and a monotone ELU
activation make each joint value nondecreasing in each local value. Both
biases are unconstrained functions of the state. Returns one value per team.
"""
struct QMIXMixer{W,B,V,C}
    input_weights::W
    input_bias::B
    output_weights::V
    output_bias::C
end

Flux.@layer QMIXMixer

function QMIXMixer(n_agents::Integer, state_dim::Integer; hidden_dim::Integer=16,
                   rng::AbstractRNG=Random.default_rng())
    agents = _positive_integer("n_agents", n_agents)
    inputs = _positive_integer("state_dim", state_dim)
    width = _positive_integer("hidden_dim", hidden_dim)
    agents <= typemax(Int) ÷ width || throw(ArgumentError("too many mixing weights"))
    init = Flux.glorot_uniform(rng)
    return QMIXMixer(Flux.Dense(inputs => width*agents, Flux.softplus; init),
                     Flux.Dense(inputs => width; init),
                     Flux.Dense(inputs => width, Flux.softplus; init),
                     Flux.Dense(inputs => 1; init))
end

function (mixer::QMIXMixer)(q, states)
    _team_columns(q, states)
    agents, batch = size(q)
    width = size(mixer.input_bias.weight, 1)
    size(mixer.input_weights.weight, 1) ÷ width == agents ||
        throw(DimensionMismatch("agent count does not match QMIX mixer"))
    # Each sample has a different hidden × agents mixing matrix.
    w = reshape(mixer.input_weights(states), width, agents, batch)
    linear = dropdims(sum(w .* reshape(q, 1, agents, batch); dims=2); dims=2)
    hidden = Flux.elu.(linear .+ mixer.input_bias(states))
    out = sum(mixer.output_weights(states) .* hidden; dims=1) .+ mixer.output_bias(states)
    return vec(out)
end

function _team_observations(obs)
    obs isa AbstractArray{<:Real,3} && !isempty(obs) ||
        throw(DimensionMismatch("expected nonempty features × agents × batch observations"))
    Base.require_one_based_indexing(obs)
    return size(obs)
end

"""
    agent_values(agent, observations)

Evaluate a shared local action-value model independently on each observation.
Inputs are features × agents × batch and outputs are actions × agents × batch.
Agent identities may be included as features. Use a columnwise model without
batch-dependent layers so one agent cannot see another agent's observation.
"""
function agent_values(agent, observations)
    features, agents, batch = _team_observations(observations)
    all(isfinite, observations) || throw(ArgumentError("observations must be finite"))
    values = agent(reshape(observations, features, :))
    values isa AbstractMatrix{<:Real} && !isempty(values) && size(values,2) == agents * batch ||
        throw(DimensionMismatch("agent must return one action-value column per observation"))
    all(isfinite, values) || throw(ArgumentError("local action values must be finite"))
    return reshape(values, :, agents, batch)
end

function _local_greedy(q)
    actions, agents, batch = size(q)
    return reshape(map(argmax, eachcol(reshape(q, actions, :))), agents, batch)
end

"""Greedy action IDs (agents × batch), using no global state. Ties take the first action."""
decentralized_actions(agent, observations) = _local_greedy(agent_values(agent, observations))

function _team_mix(mixer, q, actions, states)
    choices, agents, batch = size(q)
    actions isa AbstractMatrix && size(actions) == (agents, batch) ||
        throw(DimensionMismatch("actions must have shape agents × batch"))
    selected = gather_actions(reshape(q, choices, :), actions)
    joint = mixer(reshape(selected, agents, batch), states)
    joint isa AbstractVector{<:Real} && length(joint) == batch ||
        throw(DimensionMismatch("expected one joint value per sample"))
    all(isfinite, joint) || throw(ArgumentError("mixed values must be finite"))
    return joint
end

"""Gather one action per agent and mix them with `model=(agent=..., mixer=...)`."""
function joint_action_values(model, observations, actions, states)
    q = agent_values(model.agent, observations)
    return _team_mix(model.mixer, q, actions, states)
end

"""
    value_decomposition_targets(online, target, rewards, next_observations,
                                next_states, terminated; config=DQNConfig(), n_steps=...)

Bootstrap the team return from locally greedy actions and the target mixer.
Double selection uses the online agent, otherwise the target agent. Terminal
and zero-discount successors are removed before any forward pass. Rewards
are already accumulated over the supplied horizons.
"""
function value_decomposition_targets(online, target, rewards, next_observations,
                                     next_states, terminated; config::DQNConfig=DQNConfig(),
                                     n_steps=ones(Int, length(rewards)))
    _, _, batch = _team_observations(next_observations)
    next_states isa AbstractMatrix{<:Real} && !isempty(next_states) && size(next_states,2) == batch ||
        throw(DimensionMismatch("expected a global next state per sample"))
    Base.require_one_based_indexing(next_states)
    r = _rollout_field(rewards, (batch,), "rewards")
    flags = _episode_flags("terminated", _rollout_field(terminated, (batch,), "terminated"))
    active = iszero(config.discount) ? Int[] : findall(!, flags)
    bootstrap = zeros(Float64, 1, batch)
    if !isempty(active)
        obs = next_observations[:,:,active]
        frozen = agent_values(target.agent, obs)
        scores = config.double_q ? agent_values(online.agent, obs) : frozen
        size(scores) == size(frozen) || throw(DimensionMismatch("target action count differs"))
        bootstrap[1,active] .= _team_mix(target.mixer, frozen, _local_greedy(scores), next_states[:,active])
    end
    return dqn_targets(r, flags, bootstrap; discount=config.discount, n_steps)
end

"""
    value_decomposition_update!(online, target, opt, observations, actions, states,
                                rewards, next_observations, next_states, terminated;
                                config=DQNConfig(), n_steps=..., weights=nothing)

One joint Huber TD step on a shared reward per column. Set up the optimizer
for the entire named tuple (agent and mixer). All bootstraps are detached.
Return pre-update loss and fixed targets. Synchronize the target separately
with `hard_update!` or `polyak_update!`.
"""
function value_decomposition_update!(online, target, opt, observations, actions, states,
                                     rewards, next_observations, next_states, terminated;
                                     config::DQNConfig=DQNConfig(),
                                     n_steps=ones(Int, length(rewards)), weights=nothing)
    _check_disjoint(online, target)
    _offline_pair(online, target)
    _team_observations(observations) == _team_observations(next_observations) ||
        throw(DimensionMismatch("current and next observations must match"))
    size(states) == size(next_states) || throw(DimensionMismatch("global state shapes must match"))
    targets = value_decomposition_targets(online, target, rewards, next_observations,
                                          next_states, terminated; config, n_steps)
    loss, grad = _rl_gradient(online) do model
        q = joint_action_values(model, observations, actions, states)
        huber_loss(q .- targets; delta=config.huber_delta, weights)
    end
    Flux.update!(opt, online, grad)
    return (; loss, targets)
end
