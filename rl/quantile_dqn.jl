# Quantile regression DQN (Dabney et al., 2018). Each column is a replay sample.
function _quantile_shape(z)
    z isa AbstractArray{<:Real,3} && !isempty(z) ||
        throw(DimensionMismatch("expected a nonempty (quantiles, actions, batch) array"))
    Base.require_one_based_indexing(z)
    return size(z)
end

"""Return the action × batch means of equally weighted QR-DQN quantiles."""
function quantile_expected_values(z)
    n, _, _ = _quantile_shape(z)
    all(isfinite, z) || throw(ArgumentError("quantiles must be finite"))
    # Accumulate Float32 predictions in Float64 before ranking the actions.
    values = Float64.(z)
    means = dropdims(mean(values; dims=1); dims=1)
    all(isfinite, means) || throw(ArgumentError("expected values must remain finite"))
    return means
end

function _quantile_actions(z, actions)
    _, count, batch = _quantile_shape(z)
    ids = _batch_vector(actions)
    length(ids) == batch || throw(DimensionMismatch("expected one action per column"))
    all(i -> i isa Integer && !(i isa Bool), ids) ||
        throw(ArgumentError("actions must be non-Boolean integer indices"))
    all(i -> 1 <= i <= count, ids) || throw(BoundsError(z, actions))
    return z[:, CartesianIndex.(Int.(ids), Base.OneTo(batch))]
end

function _quantile_weights(weights, batch)
    weights === nothing && return nothing
    flat = _batch_vector(weights)
    length(flat) == batch || throw(DimensionMismatch("expected one weight per sample"))
    all(x -> x isa Real && isfinite(Float64(x)) && x >= 0, flat) ||
        throw(ArgumentError("weights must be finite and nonnegative"))
    peak = maximum(Float64.(flat))
    peak > 0 || throw(ArgumentError("at least one weight must be positive"))
    scaled = Float64.(flat) ./ peak
    return scaled ./ sum(scaled)
end

"""
    quantile_huber_loss(predictions, targets; delta=1, weights=nothing)

All-pairs quantile Huber regression with midpoint fractions (i-0.5)/N.
The inputs are N × batch and M × batch, respectively. For each transition,
sum over predicted quantiles and average over target samples. The Huber
term is divided by `delta`. Sample weights are normalized to sum to one.
"""
function quantile_huber_loss(predictions, targets; delta::Real=1, weights=nothing)
    return _quantile_huber_loss(predictions, targets, nothing, delta, weights)
end

# QR-DQN uses fixed midpoints. IQN supplies a validated N × batch fraction matrix.
function _quantile_huber_loss(predictions, targets, fractions, delta, weights)
    predictions isa AbstractMatrix{<:Real} && targets isa AbstractMatrix{<:Real} &&
        !isempty(predictions) && !isempty(targets) && size(predictions,2) == size(targets,2) ||
        throw(DimensionMismatch("expected nonempty quantile matrices of equal batch width"))
    Base.require_one_based_indexing(predictions, targets)
    all(isfinite, predictions) && all(isfinite, targets) ||
        throw(ArgumentError("quantiles and targets must be finite"))
    κ = Float64(delta)
    !(delta isa Bool) && isfinite(κ) && κ > 0 ||
        throw(ArgumentError("delta must be finite and positive"))
    n, batch = size(predictions)
    normalized = _quantile_weights(weights, batch)
    τ = if fractions === nothing
        reshape(((1:n) .- 0.5) ./ n, n, 1, 1)
    else
        size(fractions) == (n, batch) || throw(DimensionMismatch("fractions must match predictions"))
        reshape(Float64.(fractions), n, 1, batch)
    end
    # (predicted index, target index, transition). Crossing samples would
    # mix unrelated returns, even if the two quantile counts happen to match.
    u = reshape(Float64.(targets), 1, :, batch) .- reshape(Float64.(predictions), n, 1, batch)
    magnitude = abs.(u)
    bounded = min.(magnitude, κ)
    huber = (bounded ./ κ) .* (magnitude .- bounded ./ 2)
    losses = ifelse.(u .< 0, 1 .- τ, τ) .* huber
    by_sample = vec(sum(losses; dims=(1, 2))) ./ size(targets, 1)
    all(isfinite, by_sample) || throw(ArgumentError("quantile loss must remain finite"))
    return _nonnegative_mean(by_sample, normalized)
end

"""
    quantile_dqn_loss(z, actions, targets; delta=1, weights=nothing)

Gather the replay actions from a quantiles × actions × batch tensor and
compare them to the target quantiles with [`quantile_huber_loss`](@ref).
"""
function quantile_dqn_loss(z, actions, targets; delta::Real=1, weights=nothing)
    return quantile_huber_loss(_quantile_actions(z, actions), targets; delta, weights)
end

"""
    quantile_dqn_targets(rewards, terminated, target_next; online_next=nothing,
                         discount=0.99, n_steps=...)

Choose a single action by the largest mean over quantiles, breaking ties
by the first action. Supplying `online_next` enables Double QR-DQN selection.
Use every target-network quantile of that action in the n-step backup.
The result has shape (target quantiles, batch). Rewards must already include
the discounted return through the specified horizon.
"""
function quantile_dqn_targets(rewards, terminated, target_next; online_next=nothing,
                              discount::Real=0.99, n_steps=ones(Int, length(rewards)))
    n, count, batch = _quantile_shape(target_next)
    selection = online_next === nothing ? target_next : online_next
    _, actions, columns = _quantile_shape(selection)
    (actions, columns) == (count, batch) ||
        throw(DimensionMismatch("selection and target action/batch axes must agree"))
    length(rewards) == length(terminated) == length(n_steps) == batch ||
        throw(DimensionMismatch("rewards, flags and horizons must match batch width"))
    flags = _episode_flags("terminated", _batch_vector(terminated))
    γ = _probability("discount", discount)
    active = iszero(γ) ? Int[] : findall(!, flags)
    # Never rank padded terminal predictions, even if they contain NaNs.
    chosen = zeros(promote_type(Float32, eltype(target_next)), n, batch)
    if !isempty(active)
        values = quantile_expected_values(selection[:, :, active])
        ids = map(argmax, eachcol(values))
        chosen[:, active] .= target_next[:, CartesianIndex.(ids, active)]
    end
    # Each selected quantile is now a scalar backup with the same horizon.
    expand(x) = repeat(_batch_vector(x); inner=n)
    backed = dqn_targets(expand(rewards), expand(flags), reshape(chosen, 1, :);
                         discount=γ, n_steps=expand(n_steps))
    return reshape(backed, n, batch)
end

function _quantile_batch_targets(batch, online, target, config)
    active = iszero(config.discount) ? Int[] : findall(!, batch.terminated)
    # For a point mass the average over identical target samples equals
    # one copy of the reward. No model call is needed to infer its width.
    isempty(active) && return reshape(batch.rewards, 1, :), nothing
    inputs = stack(_state_vector(batch.transitions[i].next_state) for i in active)
    size(inputs,1) == size(batch.states,1) ||
        throw(DimensionMismatch("current and next feature counts must agree"))
    all(isfinite, inputs) || throw(ArgumentError("nonterminal next states must be finite"))
    next = target(inputs)
    selected = quantile_dqn_targets(batch.rewards[active], batch.terminated[active], next;
        online_next=config.double_q ? online(inputs) : nothing,
        discount=config.discount, n_steps=batch.n_steps[active])
    targets = repeat(reshape(eltype(selected).(batch.rewards), 1, :), size(selected,1), 1)
    targets[:, active] .= selected
    return targets, size(next,2)
end

"""
    quantile_dqn_update!(online, target, optimizer_state, transitions;
                         config=DQNConfig(), weights=nothing)

One CPU Flux update. Models return quantiles × actions × batch. Both action
selection and target evaluation run outside the gradient. Returns the loss
before the update and the per-sample mean prediction minus mean target
afterwards, suitable for replay priority updates. Sync the target separately.
"""
function quantile_dqn_update!(online, target, optimizer_state, transitions;
                              config::DQNConfig=DQNConfig(), weights=nothing)
    batch = _transition_batch(transitions)
    all(isfinite, batch.states) || throw(ArgumentError("states must be finite"))
    targets, actions = _quantile_batch_targets(batch, online, target, config)
    loss, grad = _rl_gradient(online) do model
        z = model(batch.states)
        actions === nothing || size(z,2) == actions ||
            throw(DimensionMismatch("online and target action counts must agree"))
        quantile_dqn_loss(z, batch.actions, targets; delta=config.huber_delta, weights)
    end
    Flux.update!(optimizer_state, online, grad)
    z = _quantile_actions(online(batch.states), batch.actions)
    errors = vec(mean(Float64.(z); dims=1) .- mean(Float64.(targets); dims=1))
    all(isfinite, errors) || throw(ErrorException("non-finite QR-DQN residual"))
    return loss, errors
end
