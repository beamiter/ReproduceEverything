# Cooperative, fully populated batches. Flatten agent first, team second,
# matching the order used by agent_values and decentralized_actions.
function _team_policy(logits, actions)
    choices, agents, batch = _team_observations(logits)
    actions isa AbstractMatrix && size(actions) == (agents, batch) ||
        throw(DimensionMismatch("expected one action per agent and team"))
    Base.require_one_based_indexing(actions)
    all(isfinite, logits) || throw(ArgumentError("policy logits must be finite"))
    return choices, agents, batch
end

function _team_states(states, batch)
    states isa AbstractMatrix{<:Real} && size(states,2) == batch && !isempty(states) ||
        throw(DimensionMismatch("expected one global state column per team"))
    Base.require_one_based_indexing(states)
    all(isfinite, states) || throw(ArgumentError("states must be finite"))
end

function _team_scalars(x, batch, label)
    return _policy_batch(label, _rollout_field(x, (batch,), label), batch)
end

function _per_agent(x, agents, batch, label)
    v = _team_scalars(x, batch, label)
    return vec(repeat(reshape(v, 1, :), agents, 1))
end

"""
    mappo_loss(logits, values, actions, old_logprobs, old_values, returns, advantages; ...)

Shared-policy MAPPO for fixed teams. Logits are actions × agents × batch.
Action IDs and old selected log probabilities are agents × batch. Each
team supplies a single centralized value, old value, return and advantage.
Clip each agent's likelihood ratio separately. Repeating the team value
in the mean preserves exactly one value loss per team. Only current
logits and current values receive gradients. Keywords follow `ppo_loss`.
"""
function mappo_loss(logits, values, actions, old_logprobs, old_values, returns, advantages; kwargs...)
    choices, agents, batch = _team_policy(logits, actions)
    old_logprobs isa AbstractMatrix{<:Real} && size(old_logprobs) == size(actions) ||
        throw(DimensionMismatch("old log probabilities must match actions"))
    all(p -> isfinite(p) && p <= 0, old_logprobs) ||
        throw(ArgumentError("old log probabilities must be finite and nonpositive"))
    fixed(x, label) = _per_agent(Flux.Zygote.dropgrad(x), agents, batch, label)
    return ppo_loss(reshape(Float64.(logits), choices, :), _per_agent(values, agents, batch, "values"),
                    vec(actions), vec(Flux.Zygote.dropgrad(old_logprobs)), fixed(old_values, "old values"),
                    fixed(returns, "returns"), fixed(advantages, "advantages"); kwargs...)
end

"""
    mappo_update!(model, opt, observations, states, actions, old_logprobs,
                  old_values, returns, advantages; ...)

One MAPPO minibatch step. Set `model=(actor=..., critic=...)` with disjoint
parameters and `opt=Flux.setup(optimizer, model)`. A shared columnwise actor
takes local observations (features × agents × batch) and produces logits.
The critic maps global states (features × batch) to one scalar per team.
Prepare team returns and advantages with `generalized_advantages` on the
original rollout. For multiple passes keep all rollout quantities fixed.
Remove padding before calling. Returns pre-update `ppo_loss` diagnostics.
"""
function mappo_update!(model, opt, observations, states, actions, old_logprobs,
                       old_values, returns, advantages; kwargs...)
    _check_disjoint(model.actor, model.critic)
    _team_states(states, _team_observations(observations)[3])
    stats, grad = _rl_gradient(model) do m
        mappo_loss(agent_values(m.actor, observations), m.critic(states), actions,
                   old_logprobs, old_values, returns, advantages; kwargs...)
    end
    Flux.update!(opt, model, grad)
    return stats
end

# One batched scalar-Q evaluation of every unilateral substitution.
# Axes of the encoded actions are (action ID, acting agent, replacement
# action, replaced agent, team). Only the replaced agent changes its ID.
function _coma_inputs(states, actions, choices)
    agents, batch = size(actions)
    ids = reshape(1:choices, choices, 1, 1, 1, 1)
    replace = reshape(1:agents, 1, agents, 1, 1, 1) .== reshape(1:agents, 1, 1, 1, agents, 1)
    joint = ifelse.(replace, reshape(1:choices, 1, 1, choices, 1, 1),
                    reshape(actions, 1, agents, 1, 1, batch))
    encoded = reshape(float(eltype(states)).(ids .== joint), choices * agents, :)
    return vcat(repeat(states; inner=(1, choices * agents)), encoded)
end

"""
    coma_action_values(critic, states, actions, n_actions)

Evaluate a scalar centralized Q(s,u) on every alternative action for each
agent, holding the other agents' sampled actions fixed. For each column
the critic receives the global state followed by one one-hot block per
agent in agent order. The output tensor has shape actions × agents × batch.
Use a deterministic columnwise critic. The batch expands by agents times
actions, so this implementation is intended for small discrete teams.
"""
function coma_action_values(critic, states, actions, n_actions::Integer)
    choices = _positive_integer("n_actions", n_actions)
    actions isa AbstractMatrix && !isempty(actions) ||
        throw(DimensionMismatch("actions must have shape agents × batch"))
    Base.require_one_based_indexing(actions)
    agents, batch = size(actions)
    _team_states(states, batch)
    all(a -> a isa Integer && !(a isa Bool), actions) ||
        throw(ArgumentError("actions must be integer IDs"))
    all(a -> 1 <= a <= choices, actions) || throw(BoundsError(1:choices, actions))
    inputs = _coma_inputs(states, actions, choices)
    q = _team_scalars(critic(inputs), size(inputs,2), "centralized action values")
    return reshape(q, choices, agents, batch)
end

function _coma_terms(logits, q, actions)
    choices, agents, batch = _team_policy(logits, actions)
    q isa AbstractArray{<:Real,3} && size(q) == size(logits) ||
        throw(DimensionMismatch("counterfactual values must match policy logits"))
    all(isfinite, q) || throw(ArgumentError("counterfactual values must be finite"))
    alternatives = reshape(Float64.(q), choices, :)
    selected = gather_actions(alternatives, actions)
    p = softmax(reshape(Float64.(logits), choices, :); dims=1)
    baseline = vec(sum(p .* alternatives; dims=1))
    advantage = reshape(Flux.Zygote.dropgrad(selected .- baseline), agents, batch)
    return selected, advantage
end

"""
    coma_advantages(logits, q, actions)

Return detached COMA advantages (agents × batch). For each agent subtract
the policy-weighted mean over its own alternative actions from its realized
team Q. Both logits and Q have shape actions × agents × batch.
"""
coma_advantages(logits, q, actions) = last(_coma_terms(logits, q, actions))

"""
    coma_loss(logits, q, actions, returns; value_coefficient=1, entropy_coefficient=0)

On-policy COMA with fixed team return targets. Average the score-function
loss over agents and teams. Fit the critic by half squared error on the
sampled joint action only. Neither the counterfactual baseline nor the
realized Q in the advantage is differentiated through the actor objective.
"""
function coma_loss(logits, q, actions, returns; value_coefficient::Real=1,
                   entropy_coefficient::Real=0)
    choices, agents, batch = size(logits)
    selected, advantage = _coma_terms(logits, q, actions)
    targets = _per_agent(Flux.Zygote.dropgrad(returns), agents, batch, "returns")
    return actor_critic_loss(reshape(Float64.(logits), choices, :), selected, vec(actions),
                             targets, vec(advantage); value_coefficient, entropy_coefficient)
end

"""
    coma_update!(model, opt, observations, states, actions, returns; ...)

One on-policy COMA step with the same local actor and optimizer layout as
`mappo_update!`. The critic is a scalar joint Q as in `coma_action_values`.
Pass one fixed Monte Carlo or bootstrapped return per team sample, with
episode boundaries handled beforehand. Use fresh on-policy actions for
each actor step. Returns pre-update loss statistics.
"""
function coma_update!(model, opt, observations, states, actions, returns; kwargs...)
    _check_disjoint(model.actor, model.critic)
    _, agents, batch = _team_observations(observations)
    actions isa AbstractMatrix && size(actions) == (agents, batch) ||
        throw(DimensionMismatch("expected one action per agent and team"))
    _team_states(states, batch)
    stats, grad = _rl_gradient(model) do m
        logits = agent_values(m.actor, observations)
        q = coma_action_values(m.critic, states, actions, size(logits,1))
        coma_loss(logits, q, actions, returns; kwargs...)
    end
    Flux.update!(opt, model, grad)
    return stats
end
