# Both planners sample an unbounded latent control sequence, then apply
# box constraints only for simulation and execution. The cost callback
# should close over the current state and simulate a fresh trajectory.
function _shooting_setup(initial, lower, upper, sigma, samples, iterations)
    initial isa AbstractMatrix{<:Real} && !isempty(initial) ||
        throw(DimensionMismatch("expected an action × horizon matrix"))
    center = Matrix{Float64}(initial)
    lo, hi = Float64(lower), Float64(upper)
    all(isfinite,center) && isfinite(lo) && isfinite(hi) && lo < hi ||
        throw(ArgumentError("expected finite controls and ordered finite bounds"))
    width = _discrete_positive("sigma",sigma)
    n = _positive_integer("samples",samples)
    passes = _positive_integer("iterations",iterations)
    return center, lo, hi, width, n, passes
end

function _shooting_cost(cost, latent, lo, hi)
    all(isfinite,latent) || throw(ArgumentError("non-finite latent sequence"))
    value = cost(clamp.(latent,lo,hi))
    value isa Real && isfinite(Float64(value)) ||
        throw(ArgumentError("trajectory cost must be a finite real number"))
    return Float64(value)
end

"""
    cem_plan(cost, initial; lower=-1, upper=1, sigma=1, min_sigma=0.05,
             samples=256, elites=max(1,samples÷8), iterations=5, rng=...)

Cross-entropy minimization. Start with a diagonal Gaussian centered at
`initial` (action × horizon). Evaluate `cost(actions)` after clipping to
the scalar bounds. Refit the latent mean and population standard deviation
per coordinate on the lowest-cost samples, flooring each deviation at
`min_sigma`. Return the best feasible sequence among the input, the
samples and the last mean, its cost, and its pre-clipping latent sequence.
For receding-horizon control execute the first column and shift the rest.
"""
function cem_plan(cost, initial; lower::Real=-1, upper::Real=1, sigma::Real=1,
                  min_sigma::Real=0.05, samples::Integer=256,
                  elites::Integer=max(1,samples÷8), iterations::Integer=5,
                  rng::AbstractRNG=Random.default_rng())
    center, lo, hi, width, n, passes = _shooting_setup(initial,lower,upper,sigma,samples,iterations)
    floor_std = _discrete_positive("min_sigma",min_sigma)
    k = _positive_integer("elites",elites)
    k <= n || throw(ArgumentError("elites cannot exceed samples"))
    scale = fill(width,size(center))
    best = copy(center)
    minimum_cost = _shooting_cost(cost,best,lo,hi)
    for _ in 1:passes
        draws = center .+ scale .* randn(rng,size(center)...,n)
        costs = [_shooting_cost(cost,v,lo,hi) for v in eachslice(draws;dims=3)]
        indices = partialsortperm(costs,1:k)
        if costs[first(indices)] < minimum_cost
            minimum_cost = costs[first(indices)]
            best .= draws[:,:,first(indices)]
        end
        elite = @view draws[:,:,indices]
        center = dropdims(mean(elite;dims=3);dims=3)
        variance = dropdims(mean(abs2,elite .- center;dims=3);dims=3)
        scale = max.(floor_std,sqrt.(variance))
    end
    final = _shooting_cost(cost,center,lo,hi)
    if final < minimum_cost
        best, minimum_cost = center, final
    end
    return (;actions=clamp.(best,lo,hi),cost=minimum_cost,latent=best)
end

"""
    mppi_plan(cost, initial; lower=-1, upper=1, sigma=1, temperature=1,
              samples=256, iterations=5, rng=...)

Gaussian path-integral control with a supplied trajectory cost. The
latent target density is proportional to exp(-cost(clamp(v))/temperature)
times N(0,sigma² I). Each iteration samples v = center + sigma*z from
N(center,sigma² I). Include the log prior/proposal ratio before normalizing
the weights. Fit the next center to the weighted mean of the *unclipped*
samples. The likelihood ratio is on latent paths, even at a saturated
control. Any explicit effort cost in the callback is additional to the
Gaussian prior. Return the clipped final mean, its cost and the latent mean.
"""
function mppi_plan(cost, initial; lower::Real=-1, upper::Real=1, sigma::Real=1,
                   temperature::Real=1, samples::Integer=256, iterations::Integer=5,
                   rng::AbstractRNG=Random.default_rng())
    center, lo, hi, width, n, passes = _shooting_setup(initial,lower,upper,sigma,samples,iterations)
    lambda = _discrete_positive("temperature",temperature)
    for _ in 1:passes
        noise = randn(rng,size(center)...,n)
        draws = center .+ width .* noise
        costs = [_shooting_cost(cost,v,lo,hi) for v in eachslice(draws;dims=3)]
        # log(p/q) = -dot(center,z)/sigma - ||center||²/(2*sigma²).
        # The last term is common to every draw, as is the minimum cost.
        baseline = minimum(costs)
        logw = [_scaled_gap(baseline,costs[i],lambda) - dot(center,z)/width
                for (i,z) in enumerate(eachslice(noise;dims=3))]
        peak = maximum(logw)
        isfinite(peak) || throw(ArgumentError("invalid importance weights"))
        weights = exp.(logw .- peak)
        weights ./= sum(weights)
        center = reshape(reshape(draws,:,n)*weights,size(center))
    end
    value = _shooting_cost(cost,center,lo,hi)
    return (;actions=clamp.(center,lo,hi),cost=value,latent=center)
end
