# Time-major GAE shared by the Flux (rl) and Lux (exp) entry points.
# Their public input checks differ, so validate optional finite-only training
# data here but keep the experimental diagnostic path able to expose NaNs.
function _rollout_gae(rewards, values, next_values, terminated, valid, truncated,
                      discount, lambda, normalize, strict)
    ndims(rewards) in (1,2) || throw(DimensionMismatch("GAE needs a vector or [time,batch] matrix"))
    all(x -> size(x)==size(rewards), (values,next_values,terminated,valid,truncated)) ||
        throw(DimensionMismatch("GAE inputs must have the same shape"))
    Base.require_one_based_indexing(rewards,values,next_values,terminated,valid,truncated)
    for (name,flags) in (("valid",valid),("terminated",terminated),("truncated",truncated))
        all(x -> x isa Real && (x==0 || x==1),flags) ||
            throw(ArgumentError("$name flags must be Bool or 0/1"))
    end
    γ, λ = Float64(discount),Float64(lambda)
    estimates = zeros(Float64,size(rewards))
    returns = zeros(Float32,size(rewards))
    first_valid = findfirst(!iszero,valid)
    first_valid === nothing && return zeros(Float32,size(rewards)),returns
    for b in axes(rewards,2)
        next_target = next_baseline = 0.
        for t in reverse(axes(rewards,1))
            if iszero(valid[t,b])
                next_target = next_baseline = 0.
                continue
            end
            reward = Float64(rewards[t,b])
            baseline = Float64(values[t,b])
            strict && !(isfinite(reward) && isfinite(baseline)) &&
                throw(ArgumentError("valid rewards and critic values must be finite"))
            target = reward
            if iszero(terminated[t,b]) && !iszero(γ)
                bootstrap = Float64(next_values[t,b])
                strict && !isfinite(bootstrap) &&
                    throw(ArgumentError("active bootstrap values must be finite"))
                if iszero(truncated[t,b]) && !iszero(λ)
                    # bootstrap + λ*(next_target - next_baseline) can erase
                    # a small next_target before the two large values cancel.
                    # Keep the critic baseline and the target separate.
                    residual = fma(-λ,next_baseline,bootstrap)
                    target = _reward_sum3(reward,γ*residual,(γ*λ)*next_target)
                else
                    target = fma(γ,bootstrap,reward)
                end
            end
            estimates[t,b] = target
            returns[t,b] = target
            strict && !isfinite(returns[t,b]) &&
                throw(ArgumentError("returns must remain finite in Float32"))
            next_target,next_baseline = target,baseline
        end
    end
    # Normalization is invariant to a common shift. Translate each term
    # first, before subtracting a potentially huge common baseline.
    y0 = normalize ? estimates[first_valid] : 0.
    v0 = normalize ? Float64(values[first_valid]) : 0.
    for i in eachindex(estimates)
        if !iszero(valid[i])
            estimates[i] = (estimates[i]-y0) - (Float64(values[i])-v0)
        end
    end
    if normalize
        keep = valid .!= 0
        samples = estimates[keep]
        scale = maximum(abs,samples)
        if iszero(scale)
            return zeros(Float32,size(rewards)),returns
        end
        scaled = samples ./ scale
        centered = scaled .- mean(scaled)
        sd = sqrt(mean(abs2,centered))
        estimates[keep] .= sd <= 1e-8/scale ? 0. : centered ./ sd
    end
    advantages = Float32.(estimates)
    strict && !all(isfinite,advantages) &&
        throw(ArgumentError("advantages must remain finite in Float32"))
    return advantages,returns
end

# Sum three terms without dropping a small one next to opposing large terms.
function _reward_sum3(x,y,z)
    s = x+y
    v = s-x
    low = (x-(s-v))+(y-v)
    result = s+z
    v = result-s
    return result+(low+((s-(result-v))+(z-v)))
end
