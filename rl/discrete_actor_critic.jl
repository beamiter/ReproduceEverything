# Discrete SAC and AWAC both integrate the current categorical policy
# exactly. Take the clipped double Q minimum separately for every action.
function _discrete_expectation(q1, q2, logits)
    _bc_scores(q1, "first critic")
    _bc_scores(q2, "second critic")
    _bc_scores(logits, "policy logits")
    size(q1) == size(q2) == size(logits) ||
        throw(DimensionMismatch("critics and actor must agree on actions and samples"))
    lower = min.(Float64.(q1), Float64.(q2))
    logp = logsoftmax(Float64.(logits); dims=1)
    p = exp.(logp)
    value = sum(p .* lower; dims=1)
    entropy = -sum(_masked_log_product(p, logp); dims=1)
    return (; lower, logp, value, entropy)
end

function _discrete_positive(name, x)
    !(x isa Bool) && isfinite(Float64(x)) && Float64(x) > 0 ||
        throw(ArgumentError("$name must be positive and finite"))
    return Float64(x)
end

function _discrete_terms(q1, q2, logits, actions, td_targets)
    # Policy improvement treats Q as a constant. Each critic only learns
    # from its own prediction of the logged action against the frozen target.
    policy = _discrete_expectation(Flux.Zygote.dropgrad(q1), Flux.Zygote.dropgrad(q2), logits)
    n = size(logits, 2)
    ids = _rollout_field(actions, (n,), "actions")
    y = _rollout_field(Flux.Zygote.dropgrad(td_targets), (n,), "TD targets")
    targets = Float64.(_policy_batch("TD targets", y, n))
    error1 = gather_actions(q1, ids) .- targets
    error2 = gather_actions(q2, ids) .- targets
    q_loss = (mean(abs2, error1) + mean(abs2, error2)) / 2
    return policy, q_loss
end

"""
    discrete_sac_loss(q1, q2, logits, actions, td_targets; alpha=0.2)

Discrete soft actor-critic loss for action × batch predictions. Minimize
the mean squared TD error across twin critics and the exact categorical
expectation of `alpha * log π - min(Q1,Q2)`. The actor sees every action,
including those absent from the batch. The entropy coefficient is fixed.
"""
function discrete_sac_loss(q1, q2, logits, actions, td_targets; alpha::Real=0.2)
    temperature = _discrete_positive("alpha", alpha)
    policy, q_loss = _discrete_terms(q1, q2, logits, actions, td_targets)
    entropy = mean(policy.entropy)
    actor_loss = -mean(policy.value) - temperature * entropy
    return (; loss=q_loss + actor_loss, q_loss, actor_loss, entropy)
end

"""
    awac_loss(q1, q2, logits, actions, td_targets; lambda=1, max_weight=100)

Discrete advantage-weighted actor-critic loss. Use the same twin critic
objective as discrete SAC. Regress the actor on logged actions with weights
`min(exp((Q(s,a)-V(s))/lambda),max_weight)`, where Q is the lower critic
and V its expectation under the current policy. Detach the whole weight,
including the policy-dependent baseline. Weights are not batch-normalized.
"""
function awac_loss(q1, q2, logits, actions, td_targets; lambda::Real=1, max_weight::Real=100)
    scale = _discrete_positive("lambda", lambda)
    cap = _discrete_positive("max_weight", max_weight)
    policy, q_loss = _discrete_terms(q1, q2, logits, actions, td_targets)
    advantage = gather_actions(policy.lower, actions) .- vec(policy.value)
    # Cap before exp to keep very large positive advantages finite.
    weights = exp.(min.(Flux.Zygote.dropgrad(advantage) ./ scale, log(cap)))
    actor_loss = -mean(_masked_log_product(weights,gather_actions(policy.logp,actions)))
    return (; loss=q_loss + actor_loss, q_loss, actor_loss, entropy=mean(policy.entropy))
end

function _discrete_update!(objective, models, target, opt, transitions, discount, tau, alpha)
    _check_disjoint(models.q1, models.q2, models.actor, target.q1, target.q2)
    critics = (; models.q1, models.q2)
    _offline_pair(critics, target)
    config = DQNConfig(; discount, double_q=false)
    batch, rate = _offline_batch(transitions, config.discount, tau)
    # Evaluate only active successors, outside AD. Passing one row of
    # expected values makes the shared n-step backup a scalar bootstrap.
    function bootstrap(x)
        p = _discrete_expectation(target.q1(x), target.q2(x), models.actor(x))
        return p.value .+ alpha .* p.entropy
    end
    targets = _transition_targets(batch, nothing, bootstrap, config)
    states = batch.states
    stats, grad = _rl_gradient(models) do m
        objective(m.q1(states), m.q2(states), m.actor(states), batch.actions, targets)
    end
    Flux.update!(opt, models, grad)
    polyak_update!(target, critics, rate)
    return (; stats..., targets)
end

"""
    discrete_sac_update!(models, target, opt, transitions; discount=0.99, tau=0.005, alpha=0.2)

Train independent Flux networks `models=(q1=...,q2=...,actor=...)` using
`opt=Flux.setup(optimizer, models)` and `target=deepcopy((; models.q1,models.q2))`.
The actor returns raw logits. Bootstrap from the expected lower target Q
plus alpha times policy entropy. For n-step transitions supply the accumulated
discounted reward, including any intermediate entropy bonuses. Return losses
and targets from before the step and Polyak-average both updated critics.
"""
function discrete_sac_update!(models, target, opt, transitions; discount::Real=0.99,
                              tau::Real=0.005, alpha::Real=0.2)
    temperature = _discrete_positive("alpha", alpha)
    return _discrete_update!(models, target, opt, transitions, discount, tau, temperature) do q1,q2,l,a,y
        discrete_sac_loss(q1, q2, l, a, y; alpha=temperature)
    end
end

"""
    awac_update!(models, target, opt, transitions; discount=0.99, tau=0.005, lambda=1, max_weight=100)

Use the same model, optimizer and target layout as [`discrete_sac_update!`](@ref).
Bootstrap from the exact policy expectation of the lower target Q without
an entropy bonus. Fit the actor with [`awac_loss`](@ref) and Polyak-average
both critics after each step.
"""
function awac_update!(models, target, opt, transitions; discount::Real=0.99, tau::Real=0.005,
                      lambda::Real=1, max_weight::Real=100)
    return _discrete_update!(models, target, opt, transitions, discount, tau, 0.) do q1,q2,l,a,y
        awac_loss(q1, q2, l, a, y; lambda, max_weight)
    end
end
