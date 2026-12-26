export OptimisticModel, optimistic_update!, optimistic_plan!, train_optimistic!

struct _OptimisticPlan
    values::Vector{Float64}
    q::Matrix{Float64}
    policy::Vector{Int}
    iterations::Int
    residual::Float64
end

"""
    OptimisticModel(n_states, n_actions; algorithm=:rmax, discount=0.95,
                    reward_bound=1, known_after=1, beta=..., legal=...,
                    tolerance=1e-10, max_iterations=10000)

Online exploration in a finite MDP with one-based IDs and rewards bounded
in absolute value by reward_bound. Tables have axes (action, state).
R-MAX freezes each pair after known_after samples. MBIE-EB (:mbie_eb)
uses every sample, adds beta/sqrt(count) to the empirical reward and
clips optimistic Q values at reward_bound/(1-discount). Unseen pairs have
that upper value. Use optimistic_update! as the only writer of statistics.
"""
struct OptimisticModel
    algorithm::Symbol
    discount::Float64
    reward_bound::Float64
    known_after::Int
    beta::Float64
    tolerance::Float64
    max_iterations::Int
    legal::BitMatrix
    counts::Matrix{Int}
    rewards::Matrix{Float64}
    successors::Array{Int,3}
    cache::Base.RefValue{Union{Nothing,_OptimisticPlan}}

    function OptimisticModel(n_states::Integer,n_actions::Integer; algorithm=:rmax,
                             discount::Real=0.95,reward_bound::Real=1,known_after::Integer=1,
                             beta::Real=algorithm===:mbie_eb ? 1 : 0, legal=nothing,
                             tolerance::Real=1e-10,max_iterations::Integer=10000)
        n = _positive_integer("n_states",n_states)
        k = _positive_integer("n_actions",n_actions)
        k <= typemax(Int) ÷ sizeof(Int) ÷ n ÷ n ||
            throw(ArgumentError("transition counts exceed address space"))
        m = _positive_integer("known_after",known_after)
        limit = _positive_integer("max_iterations",max_iterations)
        algorithm===:rmax || algorithm===:mbie_eb || throw(ArgumentError("expected :rmax or :mbie_eb"))
        any(x -> x isa Bool,(discount,reward_bound,beta,tolerance)) &&
            throw(ArgumentError("expected numeric parameters, not Boolean flags"))
        # Check signs before conversion can round a tiny negative input to -0.0.
        discount >= 0 && tolerance >= 0 && beta >= 0 ||
            throw(ArgumentError("discount, tolerance and beta must be nonnegative"))
        g,b,c,t = Float64.((discount,reward_bound,beta,tolerance))
        0 <= g < 1 && 0 < b && b/(1-g) <= floatmax(Float64)/4 ||
            throw(ArgumentError("invalid discount or reward bound"))
        isfinite(t) && t>=0 && isfinite(c) && c>=0 || throw(ArgumentError("invalid tolerance or beta"))
        algorithm===:rmax && !iszero(beta) && throw(ArgumentError("beta applies only to MBIE-EB"))
        algorithm===:mbie_eb && m!=1 && throw(ArgumentError("known_after applies only to R-MAX"))
        mask = if isnothing(legal)
            trues(k,n)
        else
            legal isa AbstractMatrix{Bool} && size(legal)==(k,n) ||
                throw(DimensionMismatch("expected Boolean actions × states mask"))
            all(any(legal;dims=1)) || throw(ArgumentError("each state needs a legal action"))
            copy(BitMatrix(legal))
        end
        new(algorithm,g,b,m,c,t,limit,mask,zeros(Int,k,n),zeros(k,n),zeros(Int,n,k,n),
            Ref{Union{Nothing,_OptimisticPlan}}(nothing))
    end
end

function _optimistic_id(x,n)
    x isa Integer && !(x isa Bool) && 1<=x<=n || throw(ArgumentError("invalid state or action ID"))
    Int(x)
end

"""
    optimistic_update!(model, state, action, reward, next_state, terminated)
    optimistic_update!(model, transition)

Record a single real step. A terminal reward counts toward the mean but
has no successor mass. A truncated episode must retain its successor.
Return true when the observation was stored, false for a frozen R-MAX pair.
"""
function optimistic_update!(m::OptimisticModel,state,action,reward::Real,next_state,terminated::Bool)
    k,n = size(m.counts)
    s,a = _optimistic_id(state,n),_optimistic_id(action,k)
    m.legal[a,s] || throw(ArgumentError("illegal action"))
    !(reward isa Bool) && -m.reward_bound <= reward <= m.reward_bound ||
        throw(ArgumentError("reward outside the model bound"))
    y = terminated ? 0 : _optimistic_id(next_state,n)
    count = m.counts[a,s]
    m.algorithm===:rmax && count>=m.known_after && return false
    count = Base.checked_add(count,1)
    m.rewards[a,s] += (Float64(reward)-m.rewards[a,s])/count
    m.counts[a,s] = count
    terminated || (m.successors[y,a,s] += 1)
    # Until threshold, the R-MAX Bellman operator has not changed.
    count >= m.known_after && (m.cache[] = nothing)
    true
end

function optimistic_update!(m::OptimisticModel,t::Transition)
    t.n_steps==1 || throw(ArgumentError("expected a one-step transition"))
    optimistic_update!(m,t.state,t.action,t.reward,t.next_state,t.terminated)
end

function _optimistic_solve!(m)
    cached = m.cache[]
    isnothing(cached) || return cached
    k,n = size(m.counts)
    upper = m.reward_bound/(1-m.discount)
    v = fill(upper,n)
    next = similar(v)
    q = fill(-Inf,k,n)
    policy = zeros(Int,n)
    for iteration in 0:m.max_iterations
        for s in 1:n
            best = -Inf
            for a in 1:k
                m.legal[a,s] || continue
                count = m.counts[a,s]
                value = upper
                if count >= m.known_after
                    # Divide by all visits, including terminal observations.
                    future = 0.0
                    for y in 1:n
                        future += (m.successors[y,a,s]/count)*v[y]
                    end
                    target = m.rewards[a,s] + m.discount*future
                    value = min(upper,target + m.beta/sqrt(count))
                end
                q[a,s] = value
                if value>best
                    best = value
                    policy[s] = a
                end
            end
            next[s] = best
        end
        residual = maximum(i -> abs(next[i]-v[i]),eachindex(v))
        if residual <= m.tolerance
            return m.cache[] = _OptimisticPlan(v,q,policy,iteration,residual)
        end
        v,next = next,v
    end
    error("optimistic planning did not converge within max_iterations")
end

"""
    optimistic_plan!(model)

Return an independent snapshot of the converged optimistic plan, with
the Bellman residual measured at values. Ties choose the first legal ID.
If the iteration limit is reached without convergence, throw without
caching an incomplete solution.
"""
function optimistic_plan!(m::OptimisticModel)
    reused = !isnothing(m.cache[])
    p = _optimistic_solve!(m)
    (;values=copy(p.values),q=copy(p.q),policy=copy(p.policy),p.iterations,p.residual,reused)
end

function select_action(m::OptimisticModel,state)
    s = _optimistic_id(state,size(m.counts,2))
    _optimistic_solve!(m).policy[s]
end

"""
    train_optimistic!(model, start, step; episodes, max_steps)

Call start() at each reset and step(state,action) exactly once per real
decision. The latter returns (next_state,reward,terminated). Return
undiscounted episode returns, lengths and terminal flags. A time limit
does not inject an artificial terminal transition into the model.
"""
function train_optimistic!(m::OptimisticModel,start,step;episodes::Integer,max_steps::Integer)
    n = _positive_integer("episodes",episodes)
    horizon = _positive_integer("max_steps",max_steps)
    returns = zeros(n)
    lengths = zeros(Int,n)
    terminated = falses(n)
    for i in 1:n
        state = start()
        for t in 1:horizon
            action = select_action(m,state)
            successor,reward,done = step(state,action)
            total = returns[i]+Float64(reward)
            isfinite(total) || throw(ArgumentError("non-finite episode return"))
            optimistic_update!(m,state,action,reward,successor,done)
            returns[i],lengths[i],terminated[i] = total,t,done
            done && break
            state = successor
        end
    end
    (;returns,lengths,terminated)
end
