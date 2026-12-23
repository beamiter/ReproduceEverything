# Shared CPU training checks. Auxiliary metrics returned by withgradient
# are evaluated at the same parameters as the loss (its first result).
function _rl_gradient(f, model)
    result, grads = Flux.withgradient(f, model)
    metrics = result isa Number ? (result,) : result
    all(isfinite, metrics) || throw(ErrorException("non-finite training objective"))
    arrays = Flux.trainables(grads[1])
    isempty(arrays) && throw(ArgumentError("model has no trainable gradient"))
    all(x -> all(isfinite, x), arrays) || throw(ErrorException("non-finite gradient"))
    return result, grads[1]
end

function _positive_f32(name, value::Real)
    x = _finite_float32(name, value)
    !(value isa Bool) && x > 0 || throw(ArgumentError("$name must be positive in Float32"))
    return x
end

function _check_disjoint(models...)
    seen = AbstractArray[]
    for model in models
        params = Flux.trainables(model)
        isempty(params) && throw(ArgumentError("expected trainable networks"))
        for p in params
            eltype(p) <: AbstractFloat && all(isfinite, p) ||
                throw(ArgumentError("network parameters must be finite floating-point values"))
            any(q -> Base.mightalias(p, q), seen) &&
                throw(ArgumentError("networks must not share parameters"))
        end
        append!(seen, params)
    end
    return nothing
end

# The actor and both critics see features × samples. Remove terminal
# columns before any next-state forward pass or random action sampling.
function _continuous_batch(states, actions, rewards, next_states, terminated, discount)
    states isa AbstractMatrix{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("states must be a nonempty feature × sample matrix"))
    n = size(states, 2)
    actions isa AbstractMatrix{<:Real} && size(actions, 2) == n && !isempty(actions) ||
        throw(DimensionMismatch("expected a nonempty action matrix with one column per state"))
    next_states isa AbstractMatrix{<:Real} && size(next_states) == size(states) ||
        throw(DimensionMismatch("states and next_states must have the same shape"))
    Base.require_one_based_indexing(states, actions, next_states)
    r = _rollout_field(rewards, (n,), "rewards")
    flags = _rollout_field(terminated, (n,), "terminated")
    done = Vector{Bool}(_episode_flags("terminated", flags))
    active = iszero(discount) ? Int[] : findall(!, done)
    all(a -> -1 <= a <= 1, actions) || throw(ArgumentError("actions must lie in [-1,1]"))
    x = Matrix{Float32}(states)
    xnext = Matrix{Float32}(next_states[:, active])
    all(isfinite, x) && all(isfinite, xnext) ||
        throw(ArgumentError("current and bootstrapped states must be finite in Float32"))
    return (;states=x, actions=Matrix{Float32}(actions),
            rewards=Float32[_finite_float32("reward", v) for v in r],
            terminated=done, active, next_states=xnext)
end

function _critic_values(critic, states, actions)
    values = critic(vcat(states, actions))
    n = size(states, 2)
    size(values) in ((n,), (1, n)) ||
        throw(DimensionMismatch("critic must predict one value per sample"))
    all(isfinite, values) || throw(ArgumentError("critic predictions must be finite"))
    return vec(values)
end
