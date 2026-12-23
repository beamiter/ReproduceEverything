# Supervised behavior cloning and discrete Batch-Constrained Q-learning.
function _bc_scores(scores, name)
    scores isa AbstractMatrix{<:Real} && !isempty(scores) ||
        throw(DimensionMismatch("$name must have nonempty [actions, batch] shape"))
    Base.require_one_based_indexing(scores)
    all(isfinite, scores) || throw(ArgumentError("$name must be finite"))
    return scores
end

"""Greedy behavior-cloning action IDs, one per column. Ties select the first action."""
bc_actions(logits) = map(argmax, eachcol(_bc_scores(logits, "logits")))

"""Mean categorical negative log likelihood of the recorded actions."""
function bc_loss(logits, actions)
    _bc_scores(logits, "logits")
    ids = _rollout_field(actions, (size(logits, 2),), "actions")
    return _nonnegative_mean(-action_logprobs(Float64.(logits), ids), nothing)
end

"""
    bc_update!(model, opt, states, actions)

One supervised Flux update using only state columns and discrete action
labels. The model outputs raw logits. Return the loss before the step.
"""
function bc_update!(model, opt, states, actions)
    _bc_scores(states, "states")
    _check_disjoint(model)
    ids = _rollout_field(actions, (size(states, 2),), "actions")
    loss, grad = _rl_gradient(model) do policy
        bc_loss(policy(states), ids)
    end
    Flux.update!(opt, model, grad)
    return loss
end

function _bcq_threshold(threshold)
    threshold isa Real && !(threshold isa Bool) && 0 <= threshold <= 1 ||
        throw(ArgumentError("threshold must lie in [0, 1]"))
    return threshold
end

"""
    bcq_actions(q, logits; threshold=0.3)

Choose the highest Q among actions whose behavior probability is at least
`threshold` times the largest probability in the column. At zero all actions
are eligible, at one only behavior modes are eligible. Equal eligible Qs
select the first action. Both inputs have shape [actions, batch].
"""
function bcq_actions(q, logits; threshold=0.3)
    _bcq_threshold(threshold)
    _bc_scores(q, "Q values")
    _bc_scores(logits, "logits")
    size(q) == size(logits) || throw(DimensionMismatch("Q values and logits must match"))
    iszero(threshold) && return map(argmax, eachcol(q))
    # log(p(a)/max p) = logits[a] - max(logits). Avoid exponentiating
    # scores, and never compare the ratio against an absolute probability.
    scores = Float64.(logits)
    eligible = scores .- maximum(scores; dims=1) .>= log(Float64(threshold))
    return map(argmax, eachcol(ifelse.(eligible, q, -Inf)))
end

function _bcq_targets(models, target, batch, discount, threshold)
    _bcq_threshold(threshold)
    config = DQNConfig(; discount, double_q=false)
    function selected_value(states)
        all(isfinite, states) || throw(ArgumentError("active next states must be finite"))
        online = models.q(states)
        actions = bcq_actions(online, models.behavior(states); threshold)
        frozen = _bc_scores(target(states), "target Q values")
        size(frozen) == size(online) || throw(DimensionMismatch("target and online Q shapes differ"))
        return reshape(gather_actions(frozen, actions), 1, :)
    end
    # Selection has already happened in selected_value, so the shared
    # terminal-aware backup sees only a single value per active sample.
    return _transition_targets(batch, nothing, selected_value, config)
end

"""
    bcq_targets(models, target, transitions; discount=0.99, threshold=0.3)

Use online Q and behavior logits to select the next action, and the target
Q network to evaluate it. Rewards already include discounting over n_steps.
Terminal and zero-discount successors are never passed to a network.
"""
function bcq_targets(models, target, transitions; discount=0.99, threshold=0.3)
    return _bcq_targets(models, target, _transition_batch(transitions), discount, threshold)
end

"""
    bcq_update!(models, target, opt, transitions; discount=0.99, threshold=0.3,
                tau=0.005, delta=1, logit_penalty=0.01)

Train discrete BCQ with independent `models=(q=..., behavior=...)`, a target
copy of `models.q`, and one Flux optimizer state for `models`. Minimize the
Huber TD loss plus supervised cross-entropy and the mean squared behavior
logits scaled by logit_penalty. Compute targets outside AD. Polyak-average
the updated Q network into the target, using tau=1 for a hard copy. Return
pre-update losses, the scaled regularizer and fixed targets.
"""
function bcq_update!(models, target, opt, transitions; discount=0.99, threshold=0.3,
                     tau=0.005, delta::Real=1, logit_penalty::Real=0.01)
    !(logit_penalty isa Bool) && isfinite(logit_penalty) && logit_penalty >= 0 ||
        throw(ArgumentError("logit_penalty must be finite and nonnegative"))
    _check_disjoint(models.q, models.behavior, target)
    _offline_pair(models.q, target)
    batch, rate = _offline_batch(transitions, discount, tau)
    targets = _bcq_targets(models, target, batch, discount, threshold)
    stats, grad = _rl_gradient(models) do m
        q = _bc_scores(m.q(batch.states), "Q values")
        logits = m.behavior(batch.states)
        size(q) == size(logits) || throw(DimensionMismatch("Q values and logits must match"))
        td_loss, _ = dqn_loss(q, batch.actions, targets; delta)
        cloning = bc_loss(logits, batch.actions)
        regularizer = iszero(logit_penalty) ? 0.0 : logit_penalty * mean(abs2, Float64.(logits))
        return (; loss=td_loss + cloning + regularizer, td_loss, bc_loss=cloning, regularizer)
    end
    Flux.update!(opt, models, grad)
    polyak_update!(target, models.q, rate)
    return (; stats..., targets)
end
