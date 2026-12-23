"""
    FQFNetwork(input_dim, n_actions; n_quantiles=8, hidden_dim=64, n_cos=64,
               rng=Random.default_rng())
    FQFNetwork(proposal, quantile)

Fully parameterized quantile function for discrete actions. By default an
independent linear proposal predicts interval logits, initially uniform.
An IQN predicts the values. A custom proposal accepts features × batch;
`quantile(states, fractions)` must return fractions × actions × batch.
"""
struct FQFNetwork{P,Q}
    proposal::P
    quantile::Q
end

Flux.@layer FQFNetwork

function FQFNetwork(input_dim::Integer, n_actions::Integer; n_quantiles::Integer=8,
                    hidden_dim::Integer=64, n_cos::Integer=64, rng=Random.default_rng())
    n = _positive_integer("n_quantiles", n_quantiles)
    n >= 2 || throw(ArgumentError("FQF needs at least two intervals"))
    q = IQNNetwork(input_dim, n_actions; hidden_dim, n_cos, rng)
    return FQFNetwork(Flux.Dense(zeros(Float32, n, input_dim)), q)
end

"""
    fqf_fractions(model, states)

Return `(; edges, midpoints, masses)` for each state column. With N
intervals, edges have N+1 rows (including 0 and 1), the other arrays N.
"""
function fqf_fractions(model::FQFNetwork, states)
    states isa AbstractVecOrMat{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("expected nonempty feature vectors or a matrix"))
    all(isfinite, states) || throw(ArgumentError("states must be finite"))
    batch = size(states,2)
    logits = _bc_scores(model.proposal(reshape(states,:,batch)), "fraction logits")
    n, b = size(logits)
    b == batch || throw(DimensionMismatch("expected one proposal per state"))
    n >= 2 || throw(ArgumentError("FQF needs at least two intervals"))
    # Leave a positive width even for a saturated softmax. Accumulate in
    # Float64, and set both endpoints exactly rather than differentiating 1.
    floor_mass = min(Float64(eps(Float32)), 0.5 / n)
    p = softmax(Float64.(logits); dims=1)
    widths = floor_mass .+ (1 - n*floor_mass) .* p
    interior = cumsum(widths; dims=1)[1:end-1,:]
    edges = vcat(zeros(1,b), interior, ones(1,b))
    lo, hi = edges[1:end-1,:], edges[2:end,:]
    return (; edges, midpoints=(lo .+ hi) ./ 2, masses=hi .- lo)
end

function _fqf_quantiles(model, states, fractions)
    z = model.quantile(reshape(states,:,size(states,2)), fractions)
    n, _, b = _quantile_shape(z)
    (n,b) == size(fractions) || throw(DimensionMismatch("quantile grid mismatch"))
    all(isfinite,z) || throw(ArgumentError("quantiles must be finite"))
    return z
end

function (model::FQFNetwork)(states)
    grid = fqf_fractions(model, states)
    quantiles = _fqf_quantiles(model, states, Flux.Zygote.dropgrad(grid.midpoints))
    return (; grid..., quantiles)
end

"""Interval-mass weighted action values (actions × batch)."""
function fqf_values(model::FQFNetwork, states)
    (; quantiles,masses) = model(states)
    values = sum(Float64.(quantiles) .* reshape(masses,size(masses,1),1,:); dims=1)
    all(isfinite,values) || throw(ArgumentError("expected values must be finite"))
    return dropdims(values;dims=1)
end

"""
    fqf_fraction_loss(edges, midpoint_q, interior_q; entropy_coefficient=0, weights=nothing)

FQF proposal gradient surrogate, not a distance. For N intervals and B
recorded actions pass (N+1) × B edges and their N × B midpoint and
(N-1) × B interior-boundary values. Only edges receive gradients. Each
interior edge reallocates mass from the right interval to the left.
"""
function fqf_fraction_loss(edges, midpoint_q, interior_q;
                           entropy_coefficient::Real=0, weights=nothing)
    all(x -> x isa AbstractMatrix{<:Real}, (edges,midpoint_q,interior_q)) ||
        throw(DimensionMismatch("expected matrices of edges and quantile values"))
    n, b = size(midpoint_q)
    n >= 2 && b > 0 && size(edges) == (n+1,b) && size(interior_q) == (n-1,b) ||
        throw(DimensionMismatch("expected N+1 edges, N midpoints and N-1 internal values"))
    c = Float64(entropy_coefficient)
    !(entropy_coefficient isa Bool) && isfinite(c) && c >= 0 ||
        throw(ArgumentError("entropy_coefficient must be finite and nonnegative"))
    x = Float64.(edges)
    widths = x[2:end,:] .- x[1:end-1,:]
    all(iszero,x[1,:]) && all(isone,x[end,:]) && all(>(0),widths) ||
        throw(ArgumentError("edges must increase strictly from zero to one"))
    m = Float64.(Flux.Zygote.dropgrad(midpoint_q))
    z = Float64.(Flux.Zygote.dropgrad(interior_q))
    all(isfinite,m) && all(isfinite,z) || throw(ArgumentError("quantiles must be finite"))
    # For ordered predictions this is 2*z_i - m_i - m_(i+1). Absolute
    # distances retain the correct direction when predicted values cross.
    direction = abs.(z .- m[1:end-1,:]) .- abs.(z .- m[2:end,:])
    losses = vec(sum(x[2:end-1,:] .* direction;dims=1) .+
                 c .* sum(widths .* log.(widths);dims=1))
    w = _quantile_weights(weights,b)
    return isnothing(w) ? mean(losses) : sum(losses .* w)
end

function _fqf_targets(online,target,batch,discount)
    gamma = _probability("discount",discount)
    active = iszero(gamma) ? Int[] : findall(!,batch.terminated)
    b = length(batch.actions)
    # A terminal return is a point mass. No forward pass is needed to
    # infer its shape, even for a custom proposal.
    if isempty(active)
        return (;targets=reshape(batch.rewards,1,b),masses=ones(1,b)), nothing
    end
    inputs = stack(_state_vector(batch.transitions[i].next_state) for i in active)
    size(inputs,1) == size(batch.states,1) ||
        throw(DimensionMismatch("current and next feature counts must agree"))
    next = target(inputs)
    values = fqf_values(online,inputs)
    n, count, _ = size(next.quantiles)
    selected = quantile_dqn_targets(batch.rewards[active],batch.terminated[active],next.quantiles;
        online_next=reshape(values,1,size(values)...),discount=gamma,n_steps=batch.n_steps[active])
    targets = repeat(reshape(eltype(selected).(batch.rewards),1,b),n,1)
    masses = fill(1/n,n,b)
    targets[:,active] .= selected
    masses[:,active] .= next.masses
    return (;targets,masses), count
end

"""
    fqf_targets(online, target, transitions; discount=0.99)

Return matrices `(; targets, masses)` for the n-step Double backup.
Choose by online expected value and retain the target network's own
interval masses. Point masses use one row when no successor is evaluated.
"""
function fqf_targets(online,target,transitions;discount::Real=0.99)
    return first(_fqf_targets(online,target,_transition_batch(transitions),discount))
end

function _fqf_regression(predictions, midpoints, backup, delta, weights)
    # Index the expanded batch by (sample, target interval). With a
    # single target per column IQN's all-pairs loss now integrates over
    # target masses, rather than counting unequal intervals equally.
    (;targets,masses) = backup
    m,b = size(targets)
    w = _quantile_weights(weights,b)
    pairs = isnothing(w) ? masses : masses .* reshape(w,1,b)
    return _quantile_huber_loss(repeat(predictions,1,m), reshape(permutedims(targets),1,:),
        repeat(Flux.Zygote.dropgrad(midpoints),1,m), delta, vec(permutedims(pairs)))
end

"""
    fqf_update!(online, target, opt, transitions; discount=0.99, delta=1,
                weights=nothing, entropy_coefficient=0)

Train both branches with `opt=Flux.setup(optimizer, online)`. Regress each
detached midpoint against the probability-weighted target distribution.
The separate proposal gradient uses detached quantile values and optional
entropy regularization. Returns pre-step losses, targets and target masses.
Synchronize both target branches separately with `hard_update!` or `polyak_update!`.
"""
function fqf_update!(online::FQFNetwork,target::FQFNetwork,opt,transitions;
                     discount::Real=0.99, delta::Real=1, weights=nothing,
                     entropy_coefficient::Real=0)
    _check_disjoint(online.proposal,online.quantile,target.proposal,target.quantile)
    batch = _transition_batch(transitions)
    backup, count = _fqf_targets(online,target,batch,discount)
    stats, grad = _rl_gradient(online) do model
        current = model(batch.states)
        n_actions = size(current.quantiles,2)
        isnothing(count) || n_actions == count ||
            throw(DimensionMismatch("online and target action counts must agree"))
        pred = _quantile_actions(current.quantiles,batch.actions)
        interior = Flux.Zygote.dropgrad(current.edges[2:end-1,:])
        z = _fqf_quantiles(model,batch.states,interior)
        size(z,2) == n_actions || throw(DimensionMismatch("quantile action counts differ"))
        fraction_loss = fqf_fraction_loss(current.edges,pred,_quantile_actions(z,batch.actions);
                                          entropy_coefficient,weights)
        quantile_loss = _fqf_regression(pred,current.midpoints,backup,delta,weights)
        return (;loss=fraction_loss+quantile_loss,quantile_loss,fraction_loss)
    end
    Flux.update!(opt,online,grad)
    return (;stats...,backup...)
end
