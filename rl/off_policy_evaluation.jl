# Log prefix weights avoid multiplying long strings of likelihood ratios.
# Finished episodes stay in the denominator as absorbing zero-reward paths.
function _ope_weights(logratios, normalized, needed)
    peak = maximum(logratios)
    if peak == -Inf
        normalized && needed && throw(ArgumentError("zero overlap at a required time step"))
        return copy(logratios),0.0
    end
    centered = logratios .- peak
    scaled = exp.(centered)
    mass = sum(scaled)
    ess = mass^2/sum(abs2,scaled)
    logw = normalized ? centered .- log(mass) : logratios .- log(length(logratios))
    return logw,ess
end

# Incorporate the signal before exponentiation in the tails. In particular
# a zero signal contributes zero even when its raw weight overflows.
function _ope_product(logw,x)
    (iszero(x) || logw == -Inf) && return 0.0
    abs(logw)<700 && return exp(logw)*x
    return copysign(exp(logw + log(abs(x))),x)
end

"""
    off_policy_estimate(rewards, target, behavior; method=:wis, discount=0.99,
                        lengths=nothing, q=nothing, values=nothing)

Estimate expected discounted return from complete episodes. Inputs are
time × episode matrices (or vectors for one episode). target and behavior
are probabilities of the recorded action. Only the first lengths[b] entries
in column b are used, defaulting to the entire column. Early terminations
retain their last likelihood ratio at all later times.

Choose trajectory importance sampling (:is), self-normalized IS (:wis),
per-decision IS (:pdis), self-normalized per-decision IS (:wpdis),
doubly robust (:dr) or weighted doubly robust (:wdr). For DR supply both
q[t,b] for the recorded action and values[t,b] for its pre-action state
under the target policy. Fit these estimates independently of the logs.
The behavior policy must cover the target policy, which cannot be verified
from recorded actions alone. Normalized estimates reject zero total weight.

Return (estimate, ess), with effective sample sizes for successive prefixes.
A low ESS indicates concentration on few paths, not a confidence interval.
"""
function off_policy_estimate(rewards,target,behavior;method::Symbol=:wis,discount::Real=0.99,
                             lengths=nothing,q=nothing,values=nothing)
    method in (:is,:wis,:pdis,:wpdis,:dr,:wdr) || throw(ArgumentError("unknown estimator"))
    normalized = method in (:wis,:wpdis,:wdr)
    trajectory = method in (:is,:wis)
    dr = method in (:dr,:wdr)
    !(discount isa Bool) && 0<=discount<=1 || throw(ArgumentError("invalid discount"))
    dr || (q===nothing && values===nothing) || throw(ArgumentError("only DR uses q and values"))
    rewards isa AbstractArray && ndims(rewards) in (1,2) && !isempty(rewards) ||
        throw(DimensionMismatch("expected nonempty time × episode data"))
    fields = dr ? (rewards,target,behavior,q,values) : (rewards,target,behavior)
    for x in fields
        x isa AbstractArray{<:Real} && size(x)==size(rewards) ||
            throw(DimensionMismatch("all estimator inputs must have the same shape"))
        Base.require_one_based_indexing(x)
    end
    steps,batch = size(rewards,1),size(rewards,2)
    lens = lengths===nothing ? fill(steps,batch) : lengths
    lens isa AbstractVector{<:Integer} && length(lens)==batch ||
        throw(DimensionMismatch("expected one length per episode"))
    Base.require_one_based_indexing(lens)
    all(n -> !(n isa Bool) && 1<=n<=steps,lens) || throw(ArgumentError("invalid episode length"))
    horizon = maximum(lens)
    logratios = zeros(batch)
    previous = fill(-log(batch),batch)
    ess = zeros(horizon)
    loggamma = log(Float64(discount))
    logfactor = estimate = 0.0
    for t in 1:horizon
        for b in 1:batch
            t>lens[b] && continue
            r,p,mu = Float64(rewards[t,b]),Float64(target[t,b]),Float64(behavior[t,b])
            isfinite(r) && 0<=p<=1 && 0<mu<=1 ||
                throw(ArgumentError("invalid reward or recorded action probability"))
            logratios[b] += log(p)-log(mu)
        end
        needed = trajectory ? t==horizon : logfactor != -Inf
        logw,ess[t] = _ope_weights(logratios,normalized,needed)
        if !trajectory
            for b in 1:batch
                t>lens[b] && continue
                r = Float64(rewards[t,b])
                if dr
                    v,a = Float64(values[t,b]),Float64(q[t,b])
                    isfinite(v) && isfinite(a) || throw(ArgumentError("invalid DR baseline"))
                    estimate += _reward_sum3(_ope_product(previous[b]+logfactor,v),
                                             -_ope_product(logw[b]+logfactor,a),
                                             _ope_product(logw[b]+logfactor,r))
                else
                    estimate += _ope_product(logw[b]+logfactor,r)
                end
            end
        end
        previous = logw
        logfactor += loggamma
    end
    if trajectory
        # The final path weight can cancel even a discount that would
        # underflow by itself. Apply their combined log before scaling r.
        for b in 1:batch
            prefix = 0.0
            for t in 1:lens[b]
                estimate += _ope_product(previous[b]+prefix,Float64(rewards[t,b]))
                prefix += loggamma
            end
        end
    end
    isfinite(estimate) || throw(ArgumentError("estimate is not representable in Float64"))
    return (;estimate,ess)
end
