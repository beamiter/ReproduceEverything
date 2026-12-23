# Each entry in the action axis of the tabular agent represents an option.
# All options can start in every nonterminal state.
function _option_successor(agent::TabularAgent{S},next_state,terminated) where {S}
    (terminated || iszero(agent.discount)) && return nothing
    next_state isa S || throw(ArgumentError("invalid next state type"))
    row = get(agent.q,next_state,nothing)
    row === nothing || all(isfinite,row) || throw(ArgumentError("invalid next option values"))
    return row
end

function _option_step(agent,row,option,target)
    old = row === nothing ? 0.0 : Float64(row[option])
    rate = Float64(agent.learning_rate)
    updated = _finite_float32("option value",(1-rate)*old + rate*target)
    return updated,target-old
end

"""
    smdp_q_update!(agent, state, option, rewards, next_state, terminated)

Semi-Markov Q-learning at an option boundary. Pass every primitive
reward in order. After k steps the continuation is discounted by gamma^k.
terminated refers to the environment, not normal option completion.
Return the signed TD error. Use select_action at decision times.
"""
function smdp_q_update!(agent::TabularAgent{S},state::S,option::Integer,
                        rewards::AbstractVector{<:Real},next_state,terminated::Bool) where {S}
    option isa Bool && throw(ArgumentError("invalid option index"))
    checkbounds(1:agent.n_actions,option)
    isempty(rewards) && throw(ArgumentError("an option must take at least one step"))
    following = _option_successor(agent,next_state,terminated)
    partials = Float64[]
    factor = 1.0
    for reward in rewards
        _add_reward!(partials,factor * _finite_float32("reward",reward))
        factor *= agent.discount
    end
    following === nothing || _add_reward!(partials,factor * maximum(following))
    value,err = _option_step(agent,get(agent.q,state,nothing),option,_reward_total(partials))
    q_values!(agent,state)[option] = value
    return err
end

"""
    intra_option_update!(agent, state, action, reward, next_state, terminated,
                         option_actions, beta)

Update every deterministic option that chooses the observed primitive
action at state. Provide one action per option and the probability beta
of ending each option at next_state. On termination or zero discount
beta can be nothing. All backups, including self-loops, use the same
pre-step table. Return the updated indices and corresponding TD errors.
"""
function intra_option_update!(agent::TabularAgent{S},state::S,action::Integer,reward::Real,
                              next_state,terminated::Bool,option_actions,beta) where {S}
    valid_action(a) = a isa Integer && !(a isa Bool) && a > 0
    n = agent.n_actions
    valid_action(action) || throw(ArgumentError("invalid primitive action"))
    option_actions isa AbstractVector && length(option_actions)==n ||
        throw(DimensionMismatch("expected one action per option"))
    Base.require_one_based_indexing(option_actions)
    all(valid_action,option_actions) || throw(ArgumentError("invalid option policy"))
    r = Float64(_finite_float32("reward",reward))
    following = _option_successor(agent,next_state,terminated)
    if !terminated && !iszero(agent.discount)
        beta isa AbstractVector && length(beta)==n ||
            throw(DimensionMismatch("expected one termination probability per option"))
        Base.require_one_based_indexing(beta)
        all(p -> p isa Real && 0 <= p <= 1,beta) ||
            throw(ArgumentError("option termination probabilities must be in [0,1]"))
    end
    options = findall(==(action),option_actions)
    best = following === nothing ? 0.0 : Float64(maximum(following))
    current = get(agent.q,state,nothing)
    updates = Vector{Float32}(undef,length(options))
    td_errors = Vector{Float64}(undef,length(options))
    for (i,o) in pairs(options)
        target = r
        if following !== nothing
            p = Float64(beta[o])
            target += agent.discount*((1-p)*following[o]+p*best)
        end
        updates[i],td_errors[i] = _option_step(agent,current,o,target)
    end
    isempty(options) || (q_values!(agent,state)[options] = updates)
    return (;options,td_errors)
end
