# Immediate-feedback, single-state bandits. The environment owns its reward
# RNG and can run multiple policies against identical potential outcomes.
"""
    UCB1(n_arms)

Select each untried arm once in order. Thereafter maximize the empirical
mean plus sqrt(2 log(t) / count) with t the number of completed pulls.
Rewards must lie in [0,1]. Ties go to the first arm.
"""
struct UCB1
    counts::Vector{Int}
    means::Vector{Float64}
    function UCB1(n_arms::Integer)
        n = _positive_integer("n_arms", n_arms)
        new(zeros(Int,n), zeros(n))
    end
end

function select_action(b::UCB1; rng::AbstractRNG=Random.default_rng())
    fresh = findfirst(iszero, b.counts)
    fresh === nothing || return fresh
    radius = 2 * log(sum(b.counts))
    return argmax(i -> b.means[i] + sqrt(radius / b.counts[i]), eachindex(b.counts))
end

function _bandit_reward(values, arm::Integer, reward::Real)
    arm isa Bool && throw(ArgumentError("expected an integer arm index"))
    checkbounds(values, arm)
    0 <= reward <= 1 || throw(ArgumentError("reward must be in [0,1]"))
    return Float64(reward)
end

"""Record the reward from the most recent pull. Returns the updated bandit."""
function bandit_update!(b::UCB1, arm::Integer, reward::Real)
    r = _bandit_reward(b.counts, arm, reward)
    b.counts[arm] += 1
    b.means[arm] += (r - b.means[arm]) / b.counts[arm]
    return b
end

"""
    BernoulliThompson(n_arms)

Thompson sampling for binary rewards. Start each arm with an independent
Beta(1,1) prior. Each decision samples a new success probability per arm.
"""
struct BernoulliThompson
    alpha::Vector{Int}
    beta::Vector{Int}
    function BernoulliThompson(n_arms::Integer)
        n = _positive_integer("n_arms", n_arms)
        new(ones(Int,n), ones(Int,n))
    end
end

# Marsaglia and Tsang (2000), Gamma(shape,1) for shape >= 1. The posterior
# shapes start at one, so the small-shape transform is unnecessary.
function _posterior_gamma(rng, shape)
    d = shape - 1/3
    c = inv(sqrt(9d))
    while true
        x = randn(rng)
        z = 1 + c*x
        z > 0 || continue
        v = z^3
        u = rand(rng)
        if u < 1 - 0.0331*x^4 || log(u) < x^2/2 + d*(1 - v + log(v))
            return d*v
        end
    end
end

function select_action(b::BernoulliThompson; rng::AbstractRNG=Random.default_rng())
    # Draw exactly once per arm, irrespective of how maxima are compared.
    best, score = 1, -Inf
    for i in eachindex(b.alpha)
        x = _posterior_gamma(rng, b.alpha[i])
        y = _posterior_gamma(rng, b.beta[i])
        p = x / (x+y)
        if p > score
            best, score = i, p
        end
    end
    return best
end

function bandit_update!(b::BernoulliThompson, arm::Integer, reward::Real)
    _bandit_reward(b.alpha, arm, reward)
    (reward == 0 || reward == 1) || throw(ArgumentError("expected a binary reward"))
    counts = reward == 1 ? b.alpha : b.beta
    counts[arm] += 1
    return b
end

"""
    EXP3(n_arms; gamma=0.1)

Adversarial bandit with exponential weights, uniform exploration mass
gamma and rewards in [0,1]. Call bandit_update! before the next decision
so the action propensity is the one used to sample that arm.
"""
struct EXP3
    logweights::Vector{Float64}
    gamma::Float64
    function EXP3(n_arms::Integer; gamma::Real=0.1)
        n = _positive_integer("n_arms", n_arms)
        g = Float64(gamma)
        !(gamma isa Bool) && 0 < gamma <= 1 && g/n > 0 ||
            throw(ArgumentError("gamma must be in (0,1] with positive uniform mass per arm"))
        new(zeros(n), g)
    end
end

"""Current EXP3 sampling probabilities, including uniform exploration."""
function bandit_probabilities(b::EXP3)
    weights = exp.(b.logweights .- maximum(b.logweights))
    return (1-b.gamma) .* (weights ./ sum(weights)) .+ b.gamma / length(weights)
end

select_action(b::EXP3; rng::AbstractRNG=Random.default_rng()) =
    sample_categorical(rng, bandit_probabilities(b))

function bandit_update!(b::EXP3, arm::Integer, reward::Real)
    r = _bandit_reward(b.logweights, arm, reward)
    p = bandit_probabilities(b)[arm]
    # Scale first to keep the correction bounded by one, even for tiny p.
    b.logweights[arm] += (b.gamma / length(b.logweights) / p) * r
    b.logweights .-= maximum(b.logweights)
    return b
end
