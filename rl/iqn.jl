"""
    IQNNetwork(input_dim, n_actions; hidden_dim=64, n_cos=64, rng=Random.default_rng())

Implicit quantile network with a cosine embedding of the requested return
fractions. Call `model(states, taus)` with a feature vector or a features ×
batch matrix. Supply one shared vector of fractions in [0,1] or a separate
column per state. The result has shape (fractions, actions, batch).
"""
struct IQNNetwork{F,E,H}
    features::F
    embedding::E
    head::H
end

Flux.@layer IQNNetwork

function IQNNetwork(input_dim::Integer, n_actions::Integer;
                    hidden_dim::Integer=64, n_cos::Integer=64,
                    rng::AbstractRNG=Random.default_rng())
    features = _positive_integer("input_dim", input_dim)
    actions = _positive_integer("n_actions", n_actions)
    width = _positive_integer("hidden_dim", hidden_dim)
    frequencies = _positive_integer("n_cos", n_cos)
    init = Flux.glorot_uniform(rng)
    return IQNNetwork(Flux.Dense(features => width, Flux.relu; init),
                      Flux.Dense(frequencies => width, Flux.relu; init),
                      Flux.Chain(Flux.Dense(width => width, Flux.relu; init),
                                 Flux.Dense(width => actions; init)))
end

function _iqn_fractions(taus, batch)
    taus isa AbstractVecOrMat{<:Real} && !isempty(taus) ||
        throw(DimensionMismatch("expected a nonempty fraction vector or matrix"))
    Base.require_one_based_indexing(taus)
    all(t -> !(t isa Bool) && 0 <= t <= 1, taus) ||
        throw(ArgumentError("fractions must lie in [0,1]"))
    taus isa AbstractVector && return repeat(reshape(taus, :, 1), 1, batch)
    size(taus, 2) == batch || throw(DimensionMismatch("expected one fraction column per state"))
    return taus
end

function (model::IQNNetwork)(states, taus)
    states isa AbstractVecOrMat{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("expected a nonempty feature vector or matrix"))
    batch = size(states, 2)
    τ = _iqn_fractions(taus, batch)
    n = size(τ, 1)
    # The embedding bias represents the constant term. Positive frequencies
    # ensure even a single cosine feature depends on the requested fraction.
    k = size(model.embedding.weight, 2)
    basis = cospi.(Float32.(1:k) .* reshape(Float32.(τ), 1, :))
    embedding = reshape(model.embedding(basis), :, n, batch)
    encoded = model.features(reshape(states, :, batch))
    hidden = embedding .* reshape(encoded, :, 1, batch)
    scores = model.head(reshape(hidden, size(encoded, 1), :))
    return permutedims(reshape(scores, :, n, batch), (2, 1, 3))
end

"""
    iqn_values(model, states, taus)

Average the requested quantiles, returning action × batch values. Uniform
midpoints on [0,1] approximate expected return. Midpoints on [0,α] estimate
the mean of the lower α fraction of returns.
"""
iqn_values(model, states, taus) = quantile_expected_values(model(states, taus))

"""
    iqn_loss(z, actions, targets, taus; delta=1, weights=nothing)

All-pairs quantile Huber loss for sampled fractions. Fraction i weights
prediction i of the recorded action against every target of the same sample.
Reduction and optional importance weights follow [`quantile_huber_loss`](@ref).
"""
function iqn_loss(z, actions, targets, taus; delta::Real=1, weights=nothing)
    predictions = _quantile_actions(z, actions)
    fractions = _iqn_fractions(taus, size(predictions, 2))
    return _quantile_huber_loss(predictions, targets, fractions, delta, weights)
end

function _iqn_targets(batch, online, target, discount, n_target, n_select, rng)
    nt = _positive_integer("n_target", n_target)
    ns = _positive_integer("n_select", n_select)
    config = DQNConfig(; discount, double_q=true)
    # The QR backup compacts nonterminal columns before calling either
    # network. The two uniform draws are independent even when nt == ns.
    evaluate(x) = target(x, rand(rng, Float32, nt, size(x, 2)))
    function select(x)
        z = online(x, rand(rng, Float32, ns, size(x, 2)))
        size(z,1) == ns || throw(DimensionMismatch("selection quantile count differs"))
        return z
    end
    values, count = _quantile_batch_targets(batch, select, evaluate, config)
    if count === nothing
        return repeat(values, nt, 1), nothing
    end
    size(values, 1) == nt || throw(DimensionMismatch("target quantile count differs"))
    return values, count
end

"""
    iqn_targets(online, target, transitions; discount=0.99, n_target=32,
                n_select=32, rng=Random.default_rng())

Double IQN targets of shape n_target × batch. Select actions using the
mean of n_select online samples, evaluate with independent target samples,
and discount by each transition's horizon. Terminal columns contain only
the accumulated reward.
"""
function iqn_targets(online, target, transitions; discount::Real=0.99,
                     n_target::Integer=32, n_select::Integer=32, rng::AbstractRNG=Random.default_rng())
    return first(_iqn_targets(_transition_batch(transitions), online, target,
                              discount, n_target, n_select, rng))
end

"""
    iqn_update!(online, target, opt, transitions; discount=0.99, delta=1,
                n_quantiles=32, n_target=32, n_select=32, weights=nothing,
                rng=Random.default_rng())

One Double IQN update. Draw independent fractions for current predictions,
action selection and target evaluation. Both bootstrap passes run outside
the gradient. Return the pre-update loss, targets and prediction fractions.
Synchronize the separate target network explicitly.
"""
function iqn_update!(online, target, opt, transitions; discount::Real=0.99, delta::Real=1,
                     n_quantiles::Integer=32, n_target::Integer=32, n_select::Integer=32,
                     weights=nothing, rng::AbstractRNG=Random.default_rng())
    n = _positive_integer("n_quantiles", n_quantiles)
    _check_disjoint(online, target)
    batch = _transition_batch(transitions)
    all(isfinite, batch.states) || throw(ArgumentError("states must be finite"))
    targets, actions = _iqn_targets(batch, online, target, discount, n_target, n_select, rng)
    taus = rand(rng, Float32, n, length(batch.actions))
    loss, grad = _rl_gradient(online) do model
        z = model(batch.states, taus)
        actions === nothing || size(z, 2) == actions ||
            throw(DimensionMismatch("online and target action counts must agree"))
        iqn_loss(z, batch.actions, targets, taus; delta, weights)
    end
    Flux.update!(opt, online, grad)
    return (; loss, targets, taus)
end
