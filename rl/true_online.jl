export TrueOnlineTrace, trace_values, true_online_td!, true_online_sarsa!

"""
    TrueOnlineTrace(n_features, n_actions=1; learning_rate=0.1, discount=0.99, lambda=0.9)

Linear true online TD(λ) or SARSA(λ) with Dutch traces. Columns of
`weights` and `eligibility` are action blocks. Use one instance per stream.
`reset!` clears episode memory and preserves learned weights.
"""
mutable struct TrueOnlineTrace
    const weights::Matrix{Float64}
    const eligibility::Matrix{Float64}
    const learning_rate::Float64
    const discount::Float64
    const lambda::Float64
    previous::Float64
    function TrueOnlineTrace(n_features::Integer, n_actions::Integer=1;
                             learning_rate::Real=0.1, discount::Real=0.99, lambda::Real=0.9)
        n = _positive_integer("n_features", n_features)
        k = _positive_integer("n_actions", n_actions)
        α = Float64(learning_rate)
        !(learning_rate isa Bool) && isfinite(α) && α > 0 ||
            throw(ArgumentError("learning_rate must be finite and positive"))
        for x in (discount, lambda)
            !(x isa Bool) && 0 <= x <= 1 || throw(ArgumentError("discount and lambda must be in [0,1]"))
        end
        new(zeros(n,k), zeros(n,k), α, Float64(discount), Float64(lambda), 0.0)
    end
end

function reset!(c::TrueOnlineTrace)
    fill!(c.eligibility, 0.0)
    c.previous = 0.0
    return c
end

function _trace_features(c, x)
    x isa AbstractVector{<:Real} && axes(x,1) == axes(c.weights,1) ||
        throw(DimensionMismatch("expected a one-based vector with one entry per feature"))
    all(t -> isfinite(Float64(t)), x) || throw(ArgumentError("nonfinite feature"))
    return x
end

function _trace_value(c, x, action)
    action isa Integer && !(action isa Bool) && 1 <= action <= size(c.weights,2) ||
        throw(ArgumentError("invalid action"))
    value = 0.0
    for i in eachindex(x)
        value += c.weights[i,action] * Float64(x[i])
    end
    isfinite(value) || throw(ArgumentError("nonfinite prediction"))
    return value
end

"""Return the linear predictions for all action blocks, without changing traces."""
function trace_values(c::TrueOnlineTrace, x)
    _trace_features(c,x)
    return [_trace_value(c,x,a) for a in axes(c.weights,2)]
end

function select_action(c::TrueOnlineTrace, x; epsilon::Real=0, rng::AbstractRNG=Random.default_rng())
    !(epsilon isa Bool) && 0 <= epsilon <= 1 || throw(ArgumentError("epsilon must be in [0,1]"))
    values = trace_values(c,x)
    return epsilon > 0 && rand(rng) < epsilon ? rand(rng,eachindex(values)) : argmax(values)
end

"""
    true_online_td!(trace, x, reward, next_x, terminated; truncated=false)

Update a single linear value function and return the pre-update TD error.
A terminal step may pass `nothing` for next_x. A time limit bootstraps
from the last observation and then resets the trace.
"""
function true_online_td!(c::TrueOnlineTrace, x, reward::Real, next_x, terminated::Bool;
                         truncated::Bool=false)
    size(c.weights,2) == 1 || throw(ArgumentError("TD prediction requires a single action block"))
    return true_online_sarsa!(c,x,1,reward,next_x,1,terminated;truncated)
end

"""
    true_online_sarsa!(trace, x, action, reward, next_x, next_action, terminated; truncated=false)

Update all action blocks using the next behavior action selected before
updating. The successor can be omitted with `nothing` on termination.
Return the signed TD error. Implements van Seijen & Sutton (2014).
"""
function true_online_sarsa!(c::TrueOnlineTrace, x, action, reward::Real, next_x,
                            next_action, terminated::Bool; truncated::Bool=false)
    α, γ, λ = c.learning_rate, c.discount, c.lambda
    _trace_features(c,x)
    (Base.mightalias(x,c.weights) || Base.mightalias(x,c.eligibility)) &&
        throw(ArgumentError("features must not alias learner state"))
    q = _trace_value(c,x,action)
    qnext = terminated || iszero(γ) ? 0.0 : _trace_value(c,_trace_features(c,next_x),next_action)
    δ = Float64(reward) + γ*qnext - q
    isfinite(δ) || throw(ArgumentError("nonfinite TD error"))
    decay = γ*λ
    # x has just one active action block. All other blocks still decay
    # and receive credit, without materializing a sparse state-action vector.
    overlap = 0.0
    if !iszero(decay)
        for i in eachindex(x)
            overlap += c.eligibility[i,action]*Float64(x[i])
        end
    end
    factor = 1 - α*decay*overlap
    correction = iszero(decay) ? 0.0 : q - c.previous
    # Validate the whole update first. Overflow in a late block must not
    # leave the earlier blocks or the episode memory partially updated.
    for commit in (false,true), a in axes(c.weights,2), i in eachindex(x)
        feature = a == action ? Float64(x[i]) : 0.0
        e = decay*c.eligibility[i,a] + factor*feature
        w = c.weights[i,a] + α*(δ*e + correction*(e-feature))
        isfinite(e) && isfinite(w) || throw(ArgumentError("nonfinite trace update"))
        if commit
            c.eligibility[i,a] = e
            c.weights[i,a] = w
        end
    end
    c.previous = qnext
    (terminated || truncated) && reset!(c)
    return δ
end
