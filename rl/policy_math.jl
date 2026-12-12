# A policy batch always has one scalar per sample. Normalize the layout
# before arithmetic so rows and columns cannot broadcast across samples.
function _policy_batch(name, values, n)
    length(values) == n || throw(DimensionMismatch("$name must contain $n samples"))
    n > 0 || throw(ArgumentError("$name cannot be empty"))
    flat = _batch_vector(values)
    eltype(flat)<:Real && all(isfinite,flat) || throw(ArgumentError("$name must contain finite real values"))
    return flat
end

function _shifted_batch(x)
    if eltype(x)<:Integer
        W = isbitstype(eltype(x)) && sizeof(eltype(x))<=8 ? Int128 : BigInt
        return Float64.(W.(x) .- W(first(x)))
    end
    T = promote_type(float(eltype(x)),Float64)
    lo,hi = extrema(x)
    return T.(x) .- (T(lo)/2+T(hi)/2)
end

"""
    explained_variance(y_true, y_pred; epsilon=1f-8)

Return 1 - Var(y_true - y_pred) / Var(y_true), or zero for target
variance at or below epsilon. Compare variances in their original units.
"""
function explained_variance(y_true,y_pred; epsilon::Real=1f-8)
    isfinite(epsilon) && epsilon>0 || throw(ArgumentError("epsilon must be finite and positive"))
    n = length(y_true)
    truth = _shifted_batch(_policy_batch("y_true",y_true,n))
    pred = _shifted_batch(_policy_batch("y_pred",y_pred,n))
    # Subtracting separate constants leaves both variances unchanged.
    # Scaling before squaring avoids Inf/Inf for large observations.
    magnitude = maximum(abs,truth)
    iszero(magnitude) && return zero(magnitude)
    normalized = truth ./ magnitude
    variance = mean(abs2,normalized .- mean(normalized))
    sqrt(variance) <= sqrt(float(epsilon))/magnitude && return zero(variance)
    scale = max(magnitude,maximum(abs,pred))
    residual = truth ./ scale .- pred ./ scale
    sd = sqrt(mean(abs2,residual .- mean(residual)))
    return 1 - ((sd/sqrt(variance))*(scale/magnitude))^2
end

function _log_ratios(new,old)
    n = length(new)
    a = _policy_batch("new log probabilities",new,n)
    b = _policy_batch("old log probabilities",old,n)
    T = promote_type(Float64,eltype(a),eltype(b))
    return T.(a) .- T.(b)
end

function _clip_threshold(clip_ratio)
    clip_ratio > 0 && isfinite(clip_ratio) ||
        throw(ArgumentError("clip_ratio must be finite and positive"))
    return Float64(clip_ratio)
end

"""Mean of r - log(r) - 1 for the sample ratios r, evaluated near r=1 by series."""
function approximate_kl(new_logprobs,old_logprobs)
    terms = _kl_term.(_log_ratios(new_logprobs,old_logprobs))
    return _nonnegative_mean(terms,nothing)
end

"""Fraction of sampling ratios outside the closed interval [1-ε,1+ε]."""
function policy_clip_fraction(new_logprobs,old_logprobs;clip_ratio::Real=0.2)
    clip = _clip_threshold(clip_ratio)
    logs = _log_ratios(new_logprobs,old_logprobs)
    low = clip<1 ? log1p(-clip) : -Inf
    return mean((logs .< low) .| (logs .> log1p(clip)))
end

"""Return one importance ratio exp(new-old) per sample, in batch order."""
importance_sampling_ratio(new_logprobs,old_logprobs) = exp.(_log_ratios(new_logprobs,old_logprobs))

"""Clipped ratios without exponentiating log ratios outside the clipping interval."""
function clipped_importance_ratio(new_logprobs,old_logprobs;clip_ratio::Real=0.2)
    clip = _clip_threshold(clip_ratio)
    logs = _log_ratios(new_logprobs,old_logprobs)
    low = clip<1 ? log1p(-clip) : -Inf
    T = promote_type(Float32,float(eltype(new_logprobs)),float(eltype(old_logprobs)))
    return T.(exp.(clamp.(logs,low,log1p(clip))))
end

function _policy_surrogate(new,old,advantages,clip_ratio)
    clip = _clip_threshold(clip_ratio)
    values = _policy_batch("advantages",advantages,length(new))
    return _surrogate_term.(_log_ratios(new,old),Float64.(values),Float64(clip))
end

# Keep low-order differences when two very large preference gaps nearly
# cancel. Scaling by four keeps all pairwise differences representable.
function _difference_parts(a,b)
    difference = a-b
    rhs = difference-a
    residual = (a-(difference-rhs))-(b+rhs)
    return difference,residual
end

function _preference_margin(chosen,rejected,ref_chosen,ref_rejected,beta)
    x,dx = _difference_parts(chosen/4,rejected/4)
    y,dy = _difference_parts(ref_chosen/4,ref_rejected/4)
    margin = (x-y)+(dx-dy)
    return 4*(beta*margin)
end
