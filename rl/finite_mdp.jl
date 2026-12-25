"""
    FiniteMDP(rewards, transitions; discount=0.99, legal=trues(size(rewards)))

Dense finite Markov decision process. rewards[a,s] is expected immediate
reward. transitions[y,a,s] is the probability of continuing in y. Missing
probability mass ends the episode with no further reward. Mark unavailable
actions false in legal. For a terminal state use one dummy action with
zero reward and no continuation. Only backward_induction allows discount=1.
"""
struct FiniteMDP
    rewards::Matrix{Float64}
    transitions::Array{Float64,3}
    legal::BitMatrix
    discount::Float64
    function FiniteMDP(rewards,transitions;discount::Real=0.99,legal=trues(size(rewards)))
        rewards isa AbstractMatrix{<:Real} && !isempty(rewards) ||
            throw(DimensionMismatch("expected nonempty actions × states rewards"))
        actions,states = size(rewards)
        transitions isa AbstractArray{<:Real,3} && size(transitions)==(states,actions,states) ||
            throw(DimensionMismatch("expected next states × actions × states"))
        legal isa AbstractMatrix{Bool} && size(legal)==size(rewards) ||
            throw(DimensionMismatch("legal must be a Boolean mask matching rewards"))
        all(any(legal;dims=1)) || throw(ArgumentError("every state needs a legal action"))
        0 <= discount <= 1 || throw(ArgumentError("discount must be in [0,1]"))
        r,p = Matrix{Float64}(rewards),Array{Float64,3}(transitions)
        all(isfinite,r) && all(x -> 0 <= x <= 1,p) ||
            throw(ArgumentError("invalid rewards or transition probabilities"))
        tol = eltype(transitions) === Float32 ? eps(Float32) : 1e-12
        for s in 1:states, a in 1:actions
            column = @view p[:,a,s]
            mass = sum(column)
            mass <= 1+tol || throw(ArgumentError("continuation probability exceeds one"))
            mass>1 && (column ./= mass)
        end
        new(r,p,BitMatrix(legal),Float64(discount))
    end
end

function _mdp_q(m,v)
    q = copy(m.rewards)
    for s in axes(q,2), a in axes(q,1)
        if m.legal[a,s]
            iszero(m.discount) || (q[a,s] += m.discount * dot(view(m.transitions,:,a,s),v))
            isfinite(q[a,s]) || throw(ArgumentError("non-finite Bellman backup"))
        else
            q[a,s] = -Inf
        end
    end
    return q
end

function _mdp_policy(m,policy)
    actions,states = size(m.rewards)
    if policy isa AbstractVector && length(policy)==states
        p = zeros(actions,states)
        for (s,a) in enumerate(policy)
            a isa Integer && !(a isa Bool) && 1 <= a <= actions && m.legal[a,s] ||
                throw(ArgumentError("invalid policy action"))
            p[a,s] = 1
        end
        return p
    end
    policy isa AbstractMatrix{<:Real} && size(policy)==size(m.rewards) ||
        throw(DimensionMismatch("expected one action or action distribution per state"))
    p = Matrix{Float64}(policy)
    mass = sum(p;dims=1)
    all(x -> 0 <= x <= 1,p) && all(iszero,p[.!m.legal]) && all(x -> abs(x-1)<=1e-7,mass) ||
        throw(ArgumentError("invalid policy distribution"))
    return p ./ mass
end

"""
    policy_evaluation(mdp, policy)

Solve the discounted Bellman equations for a deterministic vector of
1-based actions or an actions × states probability matrix. Returns
ordinary discounted rewards, excluding any entropy bonus.
"""
function policy_evaluation(m::FiniteMDP,policy)
    m.discount < 1 || throw(ArgumentError("infinite horizon requires discount < 1"))
    p = _mdp_policy(m,policy)
    states = size(p,2)
    system = zeros(states,states)
    for s in 1:states
        system[s,s] = 1
        for a in axes(p,1)
            system[s,:] .-= (m.discount*p[a,s]) .* view(m.transitions,:,a,s)
        end
    end
    v = system \ vec(sum(p .* m.rewards;dims=1))
    all(isfinite,v) || throw(ArgumentError("non-finite policy values"))
    return v
end

function _mdp_limit(m,tolerance,max_iterations)
    m.discount < 1 || throw(ArgumentError("infinite horizon requires discount < 1"))
    isfinite(Float64(tolerance)) && tolerance >= 0 || throw(ArgumentError("invalid tolerance"))
    return _positive_integer("max_iterations",max_iterations)
end

function _mdp_iterate(m,temperature,tolerance,max_iterations)
    limit = _mdp_limit(m,tolerance,max_iterations)
    v = zeros(size(m.rewards,2))
    for i in 0:limit
        q = _mdp_q(m,v)
        best = maximum(q;dims=1)
        if iszero(temperature)
            updated = vec(best)
        else
            weights = exp.(_scaled_gap.(q,best,temperature))
            mass = sum(weights;dims=1)
            updated = vec(fma.(temperature,log.(mass),best))
            all(isfinite,updated) || throw(ArgumentError("non-finite soft values"))
        end
        residual = maximum(abs,updated .- v)
        converged = residual <= tolerance
        if converged || i==limit
            # Report the iterate at which the residual was measured.
            policy = iszero(temperature) ? map(argmax,eachcol(q)) : weights ./ mass
            return (;values=v,q,policy,iterations=i,residual,converged)
        end
        v = updated
    end
end

"""Synchronous Bellman optimality backups from zero. Check converged on return."""
value_iteration(m::FiniteMDP;tolerance::Real=1e-10,max_iterations::Integer=10000) =
    _mdp_iterate(m,0.,tolerance,max_iterations)

"""Entropy-regularized value iteration. The returned policy is actions × states."""
function soft_value_iteration(m::FiniteMDP;temperature::Real=1,tolerance::Real=1e-10,
                              max_iterations::Integer=10000)
    t = _discrete_positive("temperature",temperature)
    return _mdp_iterate(m,t,tolerance,max_iterations)
end

"""Alternate exact deterministic policy evaluation and greedy improvement."""
function policy_iteration(m::FiniteMDP;initial=nothing,tolerance::Real=1e-10,
                          max_iterations::Integer=1000)
    limit = _mdp_limit(m,tolerance,max_iterations)
    initial === nothing || initial isa AbstractVector ||
        throw(ArgumentError("initial policy must be deterministic"))
    policy = initial === nothing ? map(argmax,eachcol(m.legal)) :
             map(argmax,eachcol(_mdp_policy(m,initial)))
    for i in 1:limit
        values = policy_evaluation(m,policy)
        q = _mdp_q(m,values)
        residual = maximum(abs,vec(maximum(q;dims=1)) .- values)
        greedy = map(argmax,eachcol(q))
        converged = residual <= tolerance
        if converged || greedy==policy || i==limit
            return (;values,q,policy,iterations=i,residual,converged)
        end
        policy = greedy
    end
end

"""
    backward_induction(mdp, horizon; terminal_values=zeros(...))

Optimal finite-horizon control with an optional payoff for states still
live at the horizon. Columns are chronological. The last value column is
the terminal payoff, and policy has horizon columns.
"""
function backward_induction(m::FiniteMDP,horizon::Integer;
                            terminal_values=zeros(size(m.rewards,2)))
    n = size(m.rewards,2)
    !(horizon isa Bool) && 0 <= horizon < typemax(Int) ÷ n ||
        throw(ArgumentError("invalid planning horizon"))
    tail = Float64.(_rollout_field(terminal_values,(n,),"terminal values"))
    all(isfinite,tail) || throw(ArgumentError("non-finite terminal values"))
    values = zeros(n,Int(horizon)+1)
    policy = zeros(Int,n,Int(horizon))
    values[:,end] = tail
    for t in Int(horizon):-1:1
        q = _mdp_q(m,view(values,:,t+1))
        values[:,t] = vec(maximum(q;dims=1))
        policy[:,t] = map(argmax,eachcol(q))
    end
    return (;values,policy)
end
