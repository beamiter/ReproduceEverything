function _pg_table(m,x,label)
    x isa AbstractMatrix{<:Real} && size(x)==size(m.rewards) ||
        throw(DimensionMismatch("$label must have shape actions × states"))
    a = Matrix{Float64}(x)
    all(isfinite,a) || throw(ArgumentError("$label must be finite"))
    return a
end

function _pg_kernel(m,weights)
    n = size(weights,2)
    kernel = zeros(n,n)
    for s in 1:n
        kernel[s,:] = view(m.transitions,:,:,s)*view(weights,:,s)
    end
    return kernel
end

# Difference the dynamics and rewards before adding the continuation
# value. Subtracting two rounded Q values can erase a small reward gap.
function _pg_centered(m,policy,values; include_rewards=true)
    centered = zeros(size(policy))
    partials = Float64[]
    # Intermediate differences of finite, opposite-signed returns can
    # overflow. Leave room for both rewards and both continuation sums.
    magnitude = max(maximum(abs,values),include_rewards ? maximum(abs,m.rewards) : 0.0)
    scale = magnitude > floatmax(Float64)/8 ? 0.125 : 1.0
    for s in axes(policy,2)
        ref = argmax(view(policy,:,s))
        for a in axes(policy,1)
            m.legal[a,s] && a != ref || continue
            empty!(partials)
            if include_rewards
                _add_reward!(partials,scale*m.rewards[a,s])
                _add_reward!(partials,-scale*m.rewards[ref,s])
            end
            for t in eachindex(values)
                diff = m.transitions[t,a,s]-m.transitions[t,ref,s]
                _add_reward!(partials,m.discount*diff*(scale*values[t]))
            end
            centered[a,s] = _reward_total(partials)
        end
        baseline = dot(view(policy,:,s),view(centered,:,s))
        for a in axes(policy,1)
            m.legal[a,s] && (centered[a,s] = (centered[a,s]-baseline)/scale)
        end
    end
    return centered
end

function _pg_snapshot(m,logits,start)
    m.discount<1 || throw(ArgumentError("policy search requires discount < 1"))
    theta = _pg_table(m,logits,"logits")
    start isa AbstractVector{<:Real} && length(start)==size(theta,2) ||
        throw(DimensionMismatch("expected an initial state distribution"))
    initial = Vector{Float64}(start)
    all(x -> 0<=x<=1,initial) && abs(sum(initial)-1)<=1e-7 ||
        throw(ArgumentError("invalid initial probabilities"))
    initial ./= sum(initial)
    policy = softmax(ifelse.(m.legal,theta,-Inf);dims=1)
    system = LinearAlgebra.lu(LinearAlgebra.I - m.discount*_pg_kernel(m,policy))
    values = system \ vec(sum(policy .* m.rewards;dims=1))
    # Discounted visit counts need not sum to 1/(1-gamma): missing
    # transition mass terminates the process.
    occupancy = system' \ initial
    q = _mdp_q(m,values)
    advantage = _pg_centered(m,policy,values)
    gradient = policy .* advantage .* occupancy'
    objective = dot(initial,values)
    isfinite(objective) && all(isfinite,gradient) && all(isfinite,occupancy) ||
        throw(ArgumentError("non-finite policy objective or gradient"))
    stats = (;objective,policy,values,q,advantage,occupancy,gradient)
    return (;stats,system,theta)
end

"""
    policy_gradient(mdp, logits, start)

Exact discounted return and its ascent gradient for a tabular softmax
policy in a known FiniteMDP. Supply finite actions × states logits and
initial state probabilities. occupancy is the unnormalized discounted
state visitation vector. Illegal actions have zero probability, advantage
and gradient, and q = -Inf. All computations use Float64.
"""
policy_gradient(m::FiniteMDP,logits,start) = _pg_snapshot(m,logits,start).stats

# Differentiate both Bellman equations. For a logit direction h,
# dV = (I-γP)⁻¹ Σ_a dπ Q and dd = (I-γP)⁻ᵀ γ dPᵀ d.
function _pg_hvp(m,snapshot,h)
    (;stats,system) = snapshot
    (;policy,occupancy,advantage) = stats
    dp = policy .* (h .- sum(policy .* h;dims=1))
    forcing = vec(sum(dp .* advantage;dims=1))
    dv = system \ forcing
    dd = system' \ (m.discount .* (_pg_kernel(m,dp)'*occupancy))
    # dA = dQ - Eπ[dQ] - Σ dπ A on legal actions.
    da = _pg_centered(m,policy,dv;include_rewards=false)
    da .-= ifelse.(m.legal,forcing',0.0)
    result = (dp .* advantage .+ policy .* da) .* occupancy' .+
             policy .* advantage .* dd'
    all(isfinite,result) || throw(ArgumentError("non-finite Hessian product"))
    return result
end

"""
    policy_hessian_vector(mdp, logits, start, direction)

Hessian of expected return times a logit perturbation. Reuses the policy
linear system for the directional value and visitation derivatives,
without forming a dense Hessian in parameter space.
"""
function policy_hessian_vector(m::FiniteMDP,logits,start,direction)
    snapshot = _pg_snapshot(m,logits,start)
    return _pg_hvp(m,snapshot,_pg_table(m,direction,"direction"))
end

# For a softmax table F_s = d_s (diag(π_s) - π_s π_s'). Multiplying
# this block by the advantage recovers the ordinary gradient. Null
# directions are immaterial. Leave unvisited columns untouched.
_pg_natural(stats) = ifelse.(stats.occupancy' .> 0,stats.advantage,0.0)

"""
    natural_policy_step(mdp, logits, start; step_size=1)

One tabular natural policy gradient ascent step, using the Fisher matrix
weighted by unnormalized discounted visits. Return a new logit table.
"""
function natural_policy_step(m::FiniteMDP,logits,start;step_size::Real=1)
    rate = _discrete_positive("step_size",step_size)
    snapshot = _pg_snapshot(m,logits,start)
    result = snapshot.theta .+ rate .* _pg_natural(snapshot.stats)
    all(isfinite,result) || throw(ArgumentError("non-finite policy step"))
    return result
end

"""
    tabular_trpo(mdp, logits, start; max_kl=0.01, max_backtracks=10)

One exact-model TRPO step for independent categorical logits per state.
Solve the local Fisher system analytically, scale to the quadratic KL
budget and backtrack on the policy surrogate and the actual mean
KL(old || new). Both use normalized old discounted occupancy. Return
logits, accepted, fraction, kl and surrogate_gain. A flat or rejected
step leaves the policy unchanged. The input is never mutated.
"""
function tabular_trpo(m::FiniteMDP,logits,start;max_kl::Real=0.01,max_backtracks::Integer=10)
    limit = _discrete_positive("max_kl",max_kl)
    attempts = _positive_integer("max_backtracks",max_backtracks)
    (;stats,theta) = _pg_snapshot(m,logits,start)
    p = stats.policy
    mass = stats.occupancy ./ sum(stats.occupancy)
    direction = _pg_natural(stats)
    unchanged = (;logits=theta,accepted=false,fraction=0.0,kl=0.0,surrogate_gain=0.0)
    # Normalize before squaring. A positive reward scale changes the
    # reported gain but cancels out of the trust region step.
    scale = maximum(abs,direction)
    iszero(scale) && return unchanged
    direction ./= scale
    curvature = sum(p .* direction.^2 .* mass')
    isfinite(curvature) || throw(ArgumentError("non-finite Fisher curvature"))
    curvature>0 || return unchanged
    step = direction .* (sqrt(limit)/sqrt(curvature)*sqrt(2.0))
    all(isfinite,step) || throw(ArgumentError("non-finite trust region step"))
    masked(x) = ifelse.(m.legal,x,-Inf)
    old_logp = logsoftmax(masked(theta);dims=1)
    function divergence(x)
        all(isfinite,x) || return Inf
        lp = logsoftmax(masked(x);dims=1)
        kl = sum(i -> iszero(p[i]) || iszero(mass[i[2]]) ? 0.0 :
                 mass[i[2]]*p[i]*(old_logp[i]-lp[i]),CartesianIndices(p))
        return max(0.0,kl)
    end
    function loss(x)
        all(isfinite,x) || return Inf
        return -sum((softmax(masked(x);dims=1) .- p) .* direction .* mass')
    end
    expected = sum(p .* direction .* step .* mass')
    candidate,ok,fraction = backtracking_line_search(loss,divergence,theta,step;
        maximum_constraint=limit,expected_improvement=expected,max_backtracks=attempts)
    ok || return unchanged
    return (;logits=candidate,accepted=true,fraction,kl=divergence(candidate),
            surrogate_gain=-loss(candidate)*scale)
end
