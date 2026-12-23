# Discrete offline control. Each batch is fixed before computing any gradients.
function _offline_pair(online, target)
    source = Flux.trainables(online; path=true)
    dest = Flux.trainables(target; path=true)
    length(source) == length(dest) && all(zip(source, dest)) do ((p, x), (q, y))
        p == q && size(x) == size(y)
    end || throw(DimensionMismatch("online and target critic parameters must match"))
end

function _offline_batch(transitions, discount, tau)
    rate = _positive_f32("tau", tau)
    rate <= 1 && tau <= 1 || throw(ArgumentError("tau must be in (0, 1]"))
    batch = _transition_batch(transitions)
    all(isfinite, batch.states) || throw(ArgumentError("states must be finite"))
    for t in batch.transitions
        if !t.terminated && !iszero(discount)
            all(isfinite, _state_vector(t.next_state)) ||
                throw(ArgumentError("active next states must be finite"))
        end
    end
    return batch, rate
end

function _offline_actions(q, actions)
    !isempty(q) && all(isfinite, q) || throw(ArgumentError("expected finite nonempty action values"))
    return gather_actions(q, actions)
end

"""
    cql_loss(q, actions, td_targets; alpha=1, delta=1)

Discrete conservative Q-learning with a Huber TD objective. Each column is
one state. The penalty is mean(logsumexp(Q(s,:)) - Q(s,a)) over recorded
actions, evaluated as a negative log probability to avoid cancellation.
"""
function cql_loss(q::AbstractMatrix, actions, td_targets; alpha::Real=1, delta::Real=1)
    !(alpha isa Bool) && isfinite(alpha) && alpha >= 0 ||
        throw(ArgumentError("alpha must be finite and nonnegative"))
    !isempty(q) && all(isfinite, q) || throw(ArgumentError("expected finite nonempty action values"))
    td_loss, _ = dqn_loss(q, actions, Flux.Zygote.dropgrad(td_targets); delta)
    penalty = -mean(action_logprobs(Float64.(q), actions))
    loss = iszero(alpha) ? td_loss : td_loss + alpha * penalty
    return (; loss, td_loss, penalty)
end

"""
    cql_update!(online, target, opt, transitions; config=DQNConfig(), alpha=1, tau=0.005)

Perform one CQL update on a batch of Transition objects. DQNConfig controls
Double DQN, discount and Huber delta. Apply Polyak averaging to the separate
target after the optimizer step. Return pre-update losses and fixed TD targets.
"""
function cql_update!(online, target, opt, transitions;
                     config::DQNConfig=DQNConfig(), alpha::Real=1, tau::Real=0.005)
    _check_disjoint(online, target)
    _offline_pair(online, target)
    batch, rate = _offline_batch(transitions, config.discount, tau)
    targets = _transition_targets(batch, online, target, config)
    stats, grad = _rl_gradient(online) do model
        cql_loss(model(batch.states), batch.actions, targets; alpha, delta=config.huber_delta)
    end
    Flux.update!(opt, online, grad)
    polyak_update!(target, online, rate)
    return (; stats..., targets)
end

"""
    expectile_loss(residuals; expectile=0.7)

Mean asymmetric squared error for residuals target minus prediction.
Positive residuals receive weight expectile, negative ones 1-expectile.
"""
function expectile_loss(residuals; expectile::Real=0.7)
    0 < expectile < 1 || throw(ArgumentError("expectile must be in (0, 1)"))
    r = Float64.(_policy_batch("residuals", residuals, length(residuals)))
    return mean(ifelse.(r .>= 0, expectile, 1 - expectile) .* abs2.(r))
end

"""
    iql_loss(q1, q2, values, logits, actions, td_targets, target_q;
             expectile=0.7, beta=3, max_weight=100)

Twin-critic implicit Q-learning. The two Q matrices and policy logits have
shape [actions,batch]. Supply one V, TD target and clipped target-critic
value min(Q̄₁(s,a), Q̄₂(s,a)) per sample. TD targets, target critics and
policy weights are detached. The actor uses capped exp(beta * advantage)
weights on the logged actions. beta=0 recovers ordinary behavior cloning
when max_weight >= 1.
"""
function iql_loss(q1::AbstractMatrix, q2::AbstractMatrix, values, logits::AbstractMatrix,
                  actions, td_targets, target_q; expectile::Real=0.7, beta::Real=3, max_weight::Real=100)
    size(q1) == size(q2) == size(logits) ||
        throw(DimensionMismatch("critic outputs and logits must have equal action and batch counts"))
    !(beta isa Bool) && isfinite(beta) && beta >= 0 ||
        throw(ArgumentError("beta must be finite and nonnegative"))
    !(max_weight isa Bool) && isfinite(max_weight) && max_weight > 0 ||
        throw(ArgumentError("max_weight must be finite and positive"))
    n = size(q1, 2)
    v = Float64.(_policy_batch("values", values, n))
    targets = Float64.(_policy_batch("TD targets", Flux.Zygote.dropgrad(td_targets), n))
    lower = Float64.(_policy_batch("target Q", Flux.Zygote.dropgrad(target_q), n))
    e1 = _offline_actions(q1, actions) .- targets
    e2 = _offline_actions(q2, actions) .- targets
    q_loss = (mean(abs2, e1) + mean(abs2, e2)) / 2
    advantage = lower .- v
    value_loss = expectile_loss(advantage; expectile)
    # Cap before exponentiation, including on the backward pass.
    weights = exp.(min.(beta .* Flux.Zygote.dropgrad(advantage), log(Float64(max_weight))))
    logp = action_logprobs(Float64.(logits), actions)
    all(isfinite, logp) || throw(ArgumentError("recorded actions must have finite log probabilities"))
    actor_loss = -mean(weights .* logp)
    loss = q_loss + value_loss + actor_loss
    return (; loss, q_loss, value_loss, actor_loss)
end

function _offline_value(model, states)
    predictions = model(states)
    n = size(states, 2)
    size(predictions) in ((n,), (1, n)) ||
        throw(DimensionMismatch("value model must return a vector or one row with one value per state"))
    return reshape(predictions, 1, n)
end

"""
    iql_update!(models, target, opt, transitions;
                discount=0.99, expectile=0.7, beta=3, max_weight=100, tau=0.005)

Update a named tuple (q1, q2, value, actor) with independent Flux networks
and a single optimizer state from Flux.setup. target has separate q1 and q2
copies. All losses use the same pre-update parameters. The bootstrapped
target is r + discount^n_steps * V(next), omitting terminal next states.
No action maximization or policy sampling enters either TD target.
"""
function iql_update!(models, target, opt, transitions; discount::Real=0.99,
                     expectile::Real=0.7, beta::Real=3, max_weight::Real=100, tau::Real=0.005)
    _check_disjoint(models.q1, models.q2, models.value, models.actor, target.q1, target.q2)
    critics = (; models.q1, models.q2)
    _offline_pair(critics, target)
    config = DQNConfig(; discount, double_q=false)
    batch, rate = _offline_batch(transitions, config.discount, tau)
    states, actions = batch.states, batch.actions
    # A single value row makes the existing terminal-aware n-step backup a V backup.
    targets = _transition_targets(batch, nothing, x -> _offline_value(models.value, x), config)
    q1, q2 = target.q1(states), target.q2(states)
    lower = min.(_offline_actions(q1, actions), _offline_actions(q2, actions))
    stats, grad = _rl_gradient(models) do m
        p1, p2 = m.q1(states), m.q2(states)
        size(q1) == size(q2) == size(p1) || throw(DimensionMismatch("target critic output mismatch"))
        iql_loss(p1, p2, _offline_value(m.value, states), m.actor(states),
                 actions, targets, lower; expectile, beta, max_weight)
    end
    Flux.update!(opt, models, grad)
    polyak_update!(target, critics, rate)
    return (; stats..., targets)
end
