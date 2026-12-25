"""
    TabularDataset(n_states,n_actions,transitions; discount=0.99)

Sufficient statistics for least-squares Bellman backups on a fixed batch
of one-step Transitions with integer state and action IDs. Each state must
have data. Terminated records contribute to the reward and count but not
the continuation kernel. Unobserved pairs are unavailable, never zero-payoff
alternatives. Tables use actions × states as in FiniteMDP.
"""
struct TabularDataset
    model::FiniteMDP
    counts::Matrix{Int}
    function TabularDataset(n_states::Integer,n_actions::Integer,transitions;discount::Real=0.99)
        n = _positive_integer("n_states",n_states)
        k = _positive_integer("n_actions",n_actions)
        !(discount isa Bool) && 0<=discount && Float64(discount)<1 ||
            throw(ArgumentError("infinite-horizon discount must be in [0,1)"))
        counts = zeros(Int,k,n)
        rewards = zeros(k,n)
        kernel = zeros(n,k,n)
        for t in transitions
            t isa Transition && t.n_steps==1 && isfinite(t.reward) ||
                throw(ArgumentError("expected finite, one-step transitions"))
            s,a = t.state,t.action
            _batch_state(s,n) && 1<=a<=k || throw(ArgumentError("invalid state or action"))
            counts[a,s] += 1
            rewards[a,s] += t.reward
            if !t.terminated
                _batch_state(t.next_state,n) || throw(ArgumentError("invalid successor"))
                kernel[t.next_state,a,s] += 1
            end
        end
        denominator = max.(1,counts)
        rewards ./= denominator
        kernel ./= reshape(denominator,1,k,n)
        new(FiniteMDP(rewards,kernel;discount,legal=counts .> 0),counts)
    end
end
_batch_state(s,n) = s isa Integer && !(s isa Bool) && 1<=s<=n

# Synchronous tabular regression. Report the actual returned Q iterate and
# its Bellman residual, including on early exit at the iteration limit.
function _batch_fit(rule,data,tolerance,max_iterations)
    m = data.model
    limit = _mdp_limit(m,tolerance,max_iterations)
    q = ifelse.(m.legal,0.0,-Inf)
    supported = findall(m.legal)
    policy = zeros(size(q))
    values = zeros(size(q,2))
    for i in 0:limit
        for s in eachindex(values)
            values[s] = rule(view(policy,:,s),view(q,:,s),s)
        end
        next_q = _mdp_q(m,values)
        residual = maximum(i -> abs(next_q[i]-q[i]),supported)
        converged = residual<=tolerance
        if converged || i==limit
            return (;q,values,policy,iterations=i,residual,converged)
        end
        q = next_q
    end
end

# A zero probability must suppress unsupported Q=-Inf.
_batch_expected(p,q) = sum(i -> iszero(p[i]) ? 0.0 : p[i]*q[i],eachindex(p))

"""
    fitted_q_evaluation(data,policy; tolerance=1e-10,max_iterations=10000)

Tabular FQE for a deterministic action vector or a stochastic policy matrix.
Reject positive mass outside observed support. Return q, values, policy,
iterations, residual and converged. Unsupported Q entries are -Inf.
"""
function fitted_q_evaluation(data::TabularDataset,policy;tolerance::Real=1e-10,
                             max_iterations::Integer=10000)
    fixed = _mdp_policy(data.model,policy)
    return _batch_fit(data,tolerance,max_iterations) do p,q,s
        p .= view(fixed,:,s)
        _batch_expected(p,q)
    end
end

"""Tabular fitted Q iteration over recorded actions, breaking ties by action ID."""
function fitted_q_iteration(data::TabularDataset;tolerance::Real=1e-10,
                            max_iterations::Integer=10000)
    return _batch_fit(data,tolerance,max_iterations) do p,q,s
        best = argmax(q)
        fill!(p,0.0)
        p[best] = 1.0
        q[best]
    end
end

"""
    spibb(data,baseline; min_count=2,tolerance=1e-10,max_iterations=10000)

Tabular Π_b-SPIBB. At each state, keep baseline probabilities fixed on
actions observed fewer than min_count times. Allocate all remaining mass
to the best sufficiently sampled action. The baseline must itself stay
within observed support. A count threshold alone is not a safety guarantee.
"""
function spibb(data::TabularDataset,baseline;min_count::Integer=2,tolerance::Real=1e-10,
               max_iterations::Integer=10000)
    threshold = _positive_integer("min_count",min_count)
    fixed = _mdp_policy(data.model,baseline)
    return _batch_fit(data,tolerance,max_iterations) do p,q,s
        best,mass = 0,0.0
        for a in eachindex(q)
            if data.counts[a,s]<threshold
                p[a] = fixed[a,s]
            else
                p[a] = 0
                mass += fixed[a,s]
                (best==0 || q[a]>q[best]) && (best=a)
            end
        end
        best==0 || (p[best]=mass)
        _batch_expected(p,q)
    end
end

"""
    kl_regularized_iteration(data,reference; temperature=1,tolerance=1e-10,max_iterations=10000)

Optimize empirical return minus temperature times the discounted per-state
KL(policy || reference). The policy is proportional to reference .* exp(Q/T).
Zero reference mass excludes an action. For ordinary reward without the KL
term, pass the returned policy to fitted_q_evaluation.
"""
function kl_regularized_iteration(data::TabularDataset,reference;temperature::Real=1,
                                  tolerance::Real=1e-10,max_iterations::Integer=10000)
    temp = _discrete_positive("temperature",temperature)
    prior = _mdp_policy(data.model,reference)
    return _batch_fit(data,tolerance,max_iterations) do p,q,s
        ref = view(prior,:,s)
        peak = maximum(q[a] for a in eachindex(q) if ref[a]>0)
        # Center on the best supported action. For high temperatures
        # log1p retains the deviation of the partition function from one.
        change = 0.0
        for a in eachindex(q)
            gap = _scaled_gap(q[a],peak,temp)
            p[a] = iszero(ref[a]) ? 0.0 : ref[a]*exp(gap)
            iszero(ref[a]) || (change += ref[a]*expm1(gap))
        end
        total = sum(p)
        p ./= total
        fma(temp,change > -0.5 ? log1p(change) : log(total),peak)
    end
end
