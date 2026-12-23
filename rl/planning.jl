"""
    expected_sarsa_update!(agent, state, action, reward, next_state, terminated)

Use the expectation under the agent's epsilon-greedy behavior policy for
the next value. No action is sampled. Return the signed pre-update TD error.
"""
function expected_sarsa_update!(agent::TabularAgent, state, action::Integer, reward::Real,
                                next_state, terminated::Bool)
    return _tabular_update!(agent, state, action, reward, next_state, nothing, terminated;
                            expected=true)
end

"""
    DynaQModel(agent)

Learn a deterministic transition model, keeping the latest outcome of each
observed (state, action) pair. Sample pairs uniformly for Dyna-Q planning.
Use one model per environment, with immutable state keys.
"""
struct DynaQModel{S}
    n_actions::Int
    pairs::Vector{Tuple{S,Int}}
    outcomes::Dict{Tuple{S,Int},Tuple{Float32,Union{Nothing,S},Bool}}
end

function DynaQModel(agent::TabularAgent{S}) where {S}
    return DynaQModel{S}(agent.n_actions, Tuple{S,Int}[],
                         Dict{Tuple{S,Int},Tuple{Float32,Union{Nothing,S},Bool}}())
end

Base.length(model::DynaQModel) = length(model.pairs)

"""
    dyna_q_update!(agent, model, state, action, reward, next_state, terminated;
                   planning_steps=5, rng=agent.rng)

Apply one real Q-learning update, record its outcome, then sample known
pairs with replacement for additional Q-learning backups. A terminal
transition may use `nothing` for the successor. Returns the real TD error,
number of model backups and number of distinct observed pairs.
"""
function dyna_q_update!(agent::TabularAgent{S}, model::DynaQModel{S}, state::S,
                        action::Integer, reward::Real, next_state, terminated::Bool;
                        planning_steps::Integer=5, rng::AbstractRNG=agent.rng) where {S}
    model.n_actions == agent.n_actions || throw(DimensionMismatch("model action count differs"))
    !(planning_steps isa Bool) && 0 <= planning_steps <= typemax(Int) ||
        throw(ArgumentError("planning_steps must be a nonnegative platform integer"))
    terminated || next_state isa S || throw(ArgumentError("invalid model successor"))
    td_error = q_learning_update!(agent,state,action,reward,next_state,terminated)
    key = (state, Int(action))
    haskey(model.outcomes,key) || push!(model.pairs,key)
    model.outcomes[key] = (Float32(reward), terminated ? nothing : next_state, terminated)
    for _ in 1:Int(planning_steps)
        s, a = rand(rng, model.pairs)
        r, successor, done = model.outcomes[(s,a)]
        q_learning_update!(agent,s,a,r,successor,done)
    end
    return (;td_error, planning_steps=Int(planning_steps), model_size=length(model))
end
