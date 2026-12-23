"""
    DoubleQAgent([StateType]; learning_rate=0.1, discount=0.99, epsilon=0.1,
                 n_actions=4, rng=Random.default_rng())

Two independent tabular estimates with a shared random stream. Use their
mean for behavior and randomly exchange selection and evaluation roles
for each update. The tables are agent.first.q and agent.second.q.
"""
struct DoubleQAgent{S,R<:AbstractRNG}
    first::TabularAgent{S,R}
    second::TabularAgent{S,R}
    function DoubleQAgent(::Type{S}=Tuple{Int,Int}; rng::AbstractRNG=Random.default_rng(),
                          kwargs...) where {S}
        a = TabularAgent(S; rng, kwargs...)
        b = TabularAgent(S; rng, kwargs...)
        return new{S,typeof(rng)}(a,b)
    end
end

"""Mean of the two action-value rows. Unobserved values count as zero."""
function double_q_values(agent::DoubleQAgent{S}, state::S) where {S}
    a,b = agent.first,agent.second
    row = zeros(Float64,a.n_actions)
    for table in (a.q,b.q)
        values = get(table,state,nothing)
        values === nothing || (row .+= values)
    end
    return row ./ 2
end

function select_action(agent::DoubleQAgent{S}, state::S; explore::Bool=true) where {S}
    a = agent.first
    if explore && rand(a.rng) < a.epsilon
        return rand(a.rng,1:a.n_actions)
    end
    values = double_q_values(agent,state)
    return rand(a.rng,findall(==(maximum(values)),values))
end

"""
    double_q_update!(agent, state, action, reward, next_state, terminated)

Flip a fair coin. Use the selected table to choose a maximizing next
action, break ties uniformly, and evaluate that action in the other table.
Update only the selected table. Return the signed pre-update TD error and
the identity (1 or 2) of the updated table.
"""
function double_q_update!(agent::DoubleQAgent{S}, state::S, action::Integer, reward::Real,
                          next_state, terminated::Bool) where {S}
    action isa Bool && throw(ArgumentError("expected a non-Boolean action index"))
    checkbounds(1:agent.first.n_actions,action)
    _finite_float32("reward",reward)
    terminated || iszero(agent.first.discount) || next_state isa S ||
        throw(ArgumentError("invalid next state type"))
    rng = agent.first.rng
    first = rand(rng,Bool)
    a,b = first ? (agent.first,agent.second) : (agent.second,agent.first)
    chosen = nothing
    if !terminated && !iszero(a.discount)
        values = get(a.q,next_state,nothing)
        chosen = if values === nothing
            rand(rng,1:a.n_actions)
        else
            all(isfinite,values) || throw(ArgumentError("non-finite selection values"))
            rand(rng,findall(==(maximum(values)),values))
        end
    end
    td_error = _tabular_update!(a,state,action,reward,next_state,chosen,terminated;evaluation=b.q)
    return (;td_error,table=first ? 1 : 2)
end
