"""
    SweepingModel(agent; threshold=1e-6)

Prioritized sweeping for a small deterministic MDP. Each observed pair
has one queue slot. Priorities are current absolute Bellman errors,
with ties resolved by insertion order. Scanning the queue takes linear
time in the number of known pairs. Use this model as the sole writer
of its agent's table so all queued priorities remain current.
"""
struct SweepingModel{S,A<:TabularAgent{S}}
    agent::A
    threshold::Float64
    pairs::Vector{Tuple{S,Int}}
    slots::Dict{Tuple{S,Int},Int}
    outcomes::Vector{Tuple{Float32,Union{Nothing,S},Bool}}
    predecessors::Dict{S,Set{Int}}
    priorities::Vector{Float64}
    function SweepingModel(agent::TabularAgent{S};threshold::Real=1e-6) where {S}
        !(threshold isa Bool) && isfinite(Float64(threshold)) && threshold >= 0 ||
            throw(ArgumentError("threshold must be finite and nonnegative"))
        new{S,typeof(agent)}(agent,Float64(threshold),Tuple{S,Int}[],
            Dict{Tuple{S,Int},Int}(),Tuple{Float32,Union{Nothing,S},Bool}[],
            Dict{S,Set{Int}}(),Float64[])
    end
end

Base.length(model::SweepingModel) = length(model.pairs)

function _sweep_priority(m, pair, outcome, proposed=nothing)
    state,action = pair
    reward,next,done = outcome
    a = m.agent
    lookup(s) = proposed !== nothing && isequal(s,proposed[1]) ? proposed[2] : get(a.q,s,nothing)
    row = lookup(state)
    old = row === nothing ? 0.0 : Float64(row[action])
    target = Float64(reward)
    if !done && !iszero(a.discount)
        following = lookup(next)
        following === nothing || (target += Float64(a.discount)*maximum(following))
    end
    error = target - old
    isfinite(error) || throw(ArgumentError("non-finite Bellman residual"))
    rate = Float64(a.learning_rate)
    # Do not requeue a residual smaller than the table's representable step.
    updated = _finite_float32("swept Q value",(1-rate)*old + rate*target)
    priority = updated != old && abs(error) > m.threshold ? abs(error) : 0.0
    return error,priority,updated
end

function _sweep_budget(steps)
    !(steps isa Bool) && 0 <= steps <= typemax(Int) ||
        throw(ArgumentError("planning_steps must be a nonnegative platform integer"))
    return Int(steps)
end

"""
    sweep!(model, planning_steps)

Apply up to planning_steps queued Q-learning backups. Refresh both the
updated pair and every stored predecessor, including self-loops. Return
the number actually applied. No environment interaction or RNG is used.
"""
function sweep!(m::SweepingModel, planning_steps::Integer)
    limit = _sweep_budget(planning_steps)
    steps = 0
    while steps < limit && !isempty(m.priorities)
        p,i = findmax(m.priorities)
        iszero(p) && break
        s,a = m.pairs[i]
        # Stage the new row and validate every affected predecessor before
        # committing this backup. A wide target cannot leave a stale queue.
        old = get(m.agent.q,s,nothing)
        row = old === nothing ? zeros(Float32,m.agent.n_actions) : copy(old)
        row[a] = last(_sweep_priority(m,m.pairs[i],m.outcomes[i]))
        affected = collect(get(m.predecessors,s,Set{Int}()))
        i in affected || push!(affected,i)
        priorities = [_sweep_priority(m,m.pairs[j],m.outcomes[j],(s,row))[2] for j in affected]
        q_values!(m.agent,s)[a] = row[a]
        for (j,priority) in zip(affected,priorities)
            m.priorities[j] = priority
        end
        steps += 1
    end
    return steps
end

"""
    prioritized_sweeping_update!(model, state, action, reward, next_state, terminated;
                                 planning_steps=5)

Record the latest deterministic outcome, replacing the old predecessor
edge. Enqueue the observed pair by absolute error, then spend at most
planning_steps backups in total. With a budget of zero this only records
the transition. Terminal successors may be nothing.
"""
function prioritized_sweeping_update!(m::SweepingModel{S}, state::S, action::Integer,
                                      reward::Real, next_state, terminated::Bool;
                                      planning_steps::Integer=5) where {S}
    limit = _sweep_budget(planning_steps)
    action isa Bool && throw(ArgumentError("expected a non-Boolean action index"))
    checkbounds(1:m.agent.n_actions,action)
    terminated || next_state isa S || throw(ArgumentError("invalid next state type"))
    pair = (state,Int(action))
    outcome = (_finite_float32("reward",reward),terminated ? nothing : next_state,terminated)
    td_error,priority,_ = _sweep_priority(m,pair,outcome)
    i = get(m.slots,pair,0)
    if i == 0
        push!(m.pairs,pair)
        i = length(m.pairs)
        m.slots[pair] = i
        push!(m.outcomes,outcome)
        push!(m.priorities,priority)
    else
        _,old,done = m.outcomes[i]
        if !done
            delete!(m.predecessors[old],i)
            isempty(m.predecessors[old]) && delete!(m.predecessors,old)
        end
        m.outcomes[i] = outcome
        m.priorities[i] = priority
    end
    if !terminated
        push!(get!(Set{Int},m.predecessors,next_state),i)
    end
    used = sweep!(m,limit)
    return (;td_error,planning_steps=used,model_size=length(m))
end
