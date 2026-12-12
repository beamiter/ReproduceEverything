# A vector, a row or a column denotes one weight per example. Require
# explicit [channel, time, batch] dimensions for finer-grained weights.
function _flow_weights(weights, dims, label)
    if weights isa Real
        isfinite(weights) || throw(ArgumentError("$label must be finite"))
        return weights
    end
    weights isa AbstractArray{<:Real} && all(isfinite, weights) ||
        throw(ArgumentError("$label must be finite real weights"))
    if ndims(weights) == 1 || (ndims(weights) == 2 && 1 in size(weights))
        length(weights) in (1, dims[3]) ||
            throw(DimensionMismatch("$label must have one weight per batch item"))
        return reshape(weights, 1, 1, :)
    end
    ndims(weights) == 3 && all(i -> size(weights,i) in (1,dims[i]), 1:3) ||
        throw(DimensionMismatch("$label cannot be broadcast to $dims"))
    return weights
end

# Exact integer differences preserve adjacent values beyond Float64's
# significand. Subtract in a signed type wide enough for the whole range.
function _reward_values(rewards::AbstractArray{S}) where {S}
    if S <: Integer
        W = isbitstype(S) && sizeof(S)<=8 ? Int128 : BigInt
        low = minimum(rewards; dims=2)
        return float.(W.(rewards) .- W.(low))
    end
    T = promote_type(Float32, S)
    return S === T ? rewards : T.(rewards)
end

"""
    grpo_advantages(rewards; mode=:positive, eps=1f-6)

Group-relative rewards in shape [n_mc, n_rollout, batch]. Normalize along
the rollout axis. Supported modes are the minimum-shifted reward (:positive),
the range-normalized shift (:minmax), the shift divided by population standard
deviation (:positive_normal), and the centered population z-score (:zscore).
The positive floor eps is in the units of the original rewards.
"""
function grpo_advantages(rewards::AbstractArray; mode::Symbol=:positive, eps::Real=1f-6)
    ndims(rewards) == 3 && size(rewards,2)>0 ||
        throw(ArgumentError("rewards must have shape [n_mc, n_rollout, batch] with n_rollout > 0"))
    mode in (:positive, :minmax, :positive_normal, :zscore) ||
        throw(ArgumentError("unsupported GRPO mode $mode"))
    eltype(rewards) <: Real && all(isfinite, rewards) ||
        throw(ArgumentError("rewards must contain finite real numbers"))
    r = _reward_values(rewards)
    T = eltype(r)
    floor = T(eps)
    !(eps isa Bool) && isfinite(floor) && floor>0 ||
        throw(ArgumentError("eps must be finite and positive in the computation type"))
    low = minimum(r; dims=2)
    if mode === :positive
        offset = r .- low
        all(isfinite, offset) && return offset
        T === Float32 && return Float64.(r) .- Float64.(low)
        throw(OverflowError("reward differences exceed the computation type"))
    end

    # Halve only groups with an overflowing range. Then translate before
    # normalizing, preserving adjacent large floating-point rewards.
    high = maximum(r; dims=2)
    factor = ifelse.(isfinite.(high .- low), one(T), T(0.5))
    shifted = r .* factor .- (low .* factor)
    scale = max.(maximum(shifted; dims=2), floor .* factor)
    values = shifted ./ scale
    mode === :minmax && return values
    centered = values .- mean(values; dims=2)
    sd = sqrt.(mean(abs2, centered; dims=2))
    numerator = mode === :zscore ? centered : values
    return numerator ./ max.(sd, (floor .* factor) ./ scale)
end

"""
    fpo_loss(v_pred, v_target, advantages; hard_weights=nothing)

Mean weighted squared error for velocity fields [channel, time, batch].
A vector, row or column holds one weight per batch item. An explicit
three-dimensional array can weight individual times or coordinates.
Zero-weight cells are ignored before squaring but remain in the denominator.
"""
function fpo_loss(v_pred::AbstractArray, v_target::AbstractArray, advantages;
                  hard_weights=nothing)
    size(v_pred) == size(v_target) ||
        throw(DimensionMismatch("v_pred and v_target must have the same shape"))
    ndims(v_pred) in (2,3) && !isempty(v_pred) ||
        throw(DimensionMismatch("need a nonempty velocity field [channel, time, batch]"))
    dims = (size(v_pred,1),size(v_pred,2),size(v_pred,3))
    adv = _flow_weights(advantages,dims,"advantages")
    hard = hard_weights === nothing ? 1f0 : _flow_weights(hard_weights,dims,"hard_weights")
    T = promote_type(Float32,eltype(v_pred),eltype(v_target),eltype(adv),eltype(hard))
    skip = iszero.(adv) .| iszero.(hard)
    residual = ifelse.(skip,zero(T),T.(v_pred) .- T.(v_target))
    # Pair each weight with one residual. Squaring first can overflow,
    # while multiplying the two small weights first can underflow.
    loss = mean((T.(adv) .* residual) .* (T.(hard) .* residual))
    if !isfinite(loss) && T === Float32
        wide = ifelse.(skip,0.,Float64.(v_pred) .- Float64.(v_target))
        return T(mean(Float64.(adv) .* Float64.(hard) .* wide .* wide))
    end
    return loss
end

"""Apply per-example or explicit rollout weights before computing GRPO advantages."""
function advantages_from_rewards(rewards::AbstractArray; hard_weights=nothing,
                                  mode::Symbol=:positive, eps::Real=1f-6)
    if hard_weights === nothing
        return grpo_advantages(rewards; mode, eps)
    end
    ndims(rewards)==3 || throw(ArgumentError("rewards must have three dimensions"))
    weights = _flow_weights(hard_weights,size(rewards),"hard_weights")
    T = promote_type(Float32,float(eltype(rewards)),eltype(weights))
    # Per-example scaling is invariant to group translations. Preserve
    # adjacent integer rewards before a floating-point multiplication.
    r = eltype(rewards)<:Integer && size(weights,2)==1 ? _reward_values(rewards) : rewards
    scaled = ifelse.(iszero.(weights),zero(T),T.(r) .* T.(weights))
    if T === Float32 && !all(isfinite,scaled)
        wide = ifelse.(iszero.(weights),0.,Float64.(r) .* Float64.(weights))
        result = grpo_advantages(wide; mode, eps)
        return mode===:positive ? result : T.(result)
    end
    return grpo_advantages(scaled; mode, eps)
end
