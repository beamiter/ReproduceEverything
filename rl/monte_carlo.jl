"""
    MonteCarloControl([StateType]; n_actions=4, discount=0.99,
                      epsilon=0.1, method=:first_visit, rng=Random.default_rng())

Tabular episodic control. Use :first_visit or :every_visit with episodes
collected by the epsilon-greedy policy. For :weighted, supply behavior
probabilities to weighted_mc_update! and learn a deterministic greedy
target policy. Ties always choose the lowest action ID. The log_weights
table holds log visit counts or log cumulative importance weights.
"""
struct MonteCarloControl{S,R<:AbstractRNG}
    q::Dict{S,Vector{Float64}}
    log_weights::Dict{S,Vector{Float64}}
    n_actions::Int
    discount::Float64
    epsilon::Float64
    method::Symbol
    rng::R
    function MonteCarloControl(::Type{S}=Tuple{Int,Int};n_actions::Integer=4,
                               discount::Real=0.99,epsilon::Real=0.1,method=:first_visit,
                               rng::AbstractRNG=Random.default_rng()) where {S}
        method in (:first_visit,:every_visit,:weighted) ||
            throw(ArgumentError("unknown Monte Carlo method"))
        0 <= discount <= 1 && 0 <= epsilon <= 1 ||
            throw(ArgumentError("discount and epsilon must be in [0,1]"))
        new{S,typeof(rng)}(Dict{S,Vector{Float64}}(),Dict{S,Vector{Float64}}(),
            _positive_integer("n_actions",n_actions),Float64(discount),Float64(epsilon),method,rng)
    end
end

function select_action(m::MonteCarloControl{S},state::S;explore::Bool=true) where {S}
    if explore && rand(m.rng) < m.epsilon
        return rand(m.rng,1:m.n_actions)
    end
    row = get(m.q,state,nothing)
    return row === nothing ? 1 : argmax(row)
end

function _mc_validate(m::MonteCarloControl{S},episode) where {S}
    episode isa AbstractVector && !isempty(episode) ||
        throw(ArgumentError("expected a complete nonempty episode"))
    Base.require_one_based_indexing(episode)
    for (i,t) in pairs(episode)
        t isa Transition && t.state isa S && t.next_state isa S && t.n_steps==1 &&
            isfinite(t.reward) && 1 <= t.action <= m.n_actions ||
            throw(ArgumentError("invalid one-step transition"))
        t.terminated == (i==length(episode)) ||
            throw(ArgumentError("only the final transition must terminate"))
        i==1 || isequal(episode[i-1].next_state,t.state) ||
            throw(ArgumentError("noncontiguous episode"))
    end
end

function _mc_average!(m,t,g,logw)
    q = get!(() -> zeros(m.n_actions),m.q,t.state)
    totals = get!(() -> fill(-Inf,m.n_actions),m.log_weights,t.state)
    a = t.action
    # W/(C+W) without forming the possibly enormous product W.
    old = totals[a]
    totals[a] = max(old,logw) + log1p(exp(-abs(old-logw)))
    # A fraction rounded to one can still leave a material contribution
    # from a much larger old return. Compute both shares independently.
    q[a] = exp(old-totals[a])*q[a] + exp(logw-totals[a])*g
    return argmax(q)
end

"""
    mc_update!(control, episode)

Update sample means of discounted returns from a complete vector of
one-step Transitions. First visits are defined in chronological order
for each state-action pair. Return the number of updates.
"""
function mc_update!(m::MonteCarloControl{S},episode) where {S}
    m.method == :weighted && throw(ArgumentError("use weighted_mc_update! for :weighted"))
    _mc_validate(m,episode)
    keep = trues(length(episode))
    if m.method == :first_visit
        seen = Set{Tuple{S,Int}}()
        for (i,t) in pairs(episode)
            key = (t.state,t.action)
            keep[i] = !(key in seen)
            push!(seen,key)
        end
    end
    g = 0.0
    for i in reverse(eachindex(episode))
        t = episode[i]
        g = t.reward+m.discount*g
        keep[i] && _mc_average!(m,t,g,0.0)
    end
    return count(keep)
end

"""
    weighted_mc_update!(control, episode, behavior)

Off-policy Monte Carlo control with weighted importance sampling.
behavior[t] is the probability assigned to the recorded action when
it was drawn. Update Q before testing whether that action is greedy.
Only later actions enter a pair's importance weight. Stop at the first
backward mismatch. Return the number of updates.
"""
function weighted_mc_update!(m::MonteCarloControl,episode,behavior)
    m.method == :weighted || throw(ArgumentError("expected a :weighted control"))
    _mc_validate(m,episode)
    probabilities = _rollout_field(behavior,(length(episode),),"behavior")
    all(p -> p isa Real && 0 < Float64(p) <= 1,probabilities) ||
        throw(ArgumentError("behavior probabilities must be in (0,1]"))
    logw = g = 0.0
    updates = 0
    for i in reverse(eachindex(episode))
        t = episode[i]
        g = t.reward+m.discount*g
        greedy = _mc_average!(m,t,g,logw)
        updates += 1
        t.action==greedy || break
        logw -= log(Float64(probabilities[i]))
    end
    return updates
end
