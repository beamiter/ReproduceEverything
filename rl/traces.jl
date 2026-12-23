"""
    TraceControl(agent; lambda=0.9)

Attach accumulating eligibility traces to a TabularAgent. Use a separate
instance per trajectory. A terminal or truncated transition clears the
traces. Call reset! to abandon a partial trajectory without losing Q.
"""
struct TraceControl{S,A<:TabularAgent{S}}
    agent::A
    lambda::Float64
    traces::Dict{Tuple{S,Int},Float64}
    function TraceControl(agent::TabularAgent{S}; lambda::Real=0.9) where {S}
        !(lambda isa Bool) && 0 <= lambda <= 1 ||
            throw(ArgumentError("lambda must lie in [0,1]"))
        new{S,typeof(agent)}(agent, Float64(lambda), Dict{Tuple{S,Int},Float64}())
    end
end

function reset!(control::TraceControl)
    empty!(control.traces)
    return control
end

function _trace_action(agent, a)
    a isa Integer && !(a isa Bool) || throw(ArgumentError("expected an action index"))
    checkbounds(1:agent.n_actions, a)
    return Int(a)
end

function _trace_step!(c::TraceControl{S}, state::S, action, reward, next_state,
                      next_action, terminated, truncated, watkins) where {S}
    agent = c.agent
    a = _trace_action(agent, action)
    gamma = Float64(agent.discount)
    target = Float64(_finite_float32("reward", reward))
    decay = terminated || truncated ? 0.0 : gamma*c.lambda
    if !terminated && gamma > 0
        next_state isa S || throw(ArgumentError("invalid next state type"))
        # Determine greediness using the old table, including on self-loops.
        # No behavior action is needed when Watkins' traces will be cleared.
        need_action = !watkins || !iszero(decay)
        b = need_action ? _trace_action(agent, next_action) : nothing
        row = get(agent.q, next_state, nothing)
        if row !== nothing
            bootstrap = watkins ? maximum(row) : row[b]
            if watkins && need_action && row[b] != bootstrap
                decay = 0.0
            end
            target += gamma*bootstrap
        end
    end
    function old(s,i)
        row = get(agent.q, s, nothing)
        return row === nothing ? 0.0 : Float64(row[i])
    end
    delta = target - old(state,a)
    isfinite(delta) || throw(ArgumentError("TD error must be finite"))
    # Stage all changes before committing. A wide update to an older trace
    # must not leave the rest of the trajectory half updated.
    e = copy(c.traces)
    key = (state,a)
    e[key] = get(e,key,0.0) + 1
    function updated(pair,weight)
        previous = old(pair...)
        rate = agent.learning_rate * weight
        # Avoid losing a small target to cancellation at rate one. Other
        # pairs receive the TD error from the current pair, not their own.
        value = isequal(pair,key) ? (1-rate)*previous + rate*target : previous + rate*delta
        return _finite_float32("updated Q value",value)
    end
    updates = [(pair[1],pair[2],updated(pair,weight)) for (pair,weight) in e]
    for (s,i,value) in updates
        q_values!(agent,s)[i] = value
    end
    empty!(c.traces)
    if !iszero(decay)
        for (pair,weight) in e
            v = decay*weight
            iszero(v) || (c.traces[pair] = v)
        end
    end
    return delta
end

"""
    sarsa_lambda_update!(control, s, a, r, next, next_action, terminated; truncated=false)

Accumulate the current trace, propagate the SARSA TD error through all
traces, then decay them by discount * lambda. At a time limit provide
the next action for bootstrapping. A terminal may pass nothing for both
successor fields. Return the signed TD error before updating the table.
"""
function sarsa_lambda_update!(control::TraceControl, s, a::Integer, r::Real,
                              next, next_action, terminated::Bool; truncated::Bool=false)
    return _trace_step!(control,s,a,r,next,next_action,terminated,truncated,false)
end

"""
    watkins_q_lambda_update!(control, s, a, r, next, next_action, terminated; truncated=false)

Use a max-Q bootstrap. After propagating the TD error, cut the traces
when the behavior action at the successor is not greedy. All maximizing
ties preserve traces. Truncation keeps the bootstrap and clears traces.
Return the signed TD error before the update.
"""
function watkins_q_lambda_update!(control::TraceControl, s, a::Integer, r::Real,
                                 next, next_action, terminated::Bool; truncated::Bool=false)
    return _trace_step!(control,s,a,r,next,next_action,terminated,truncated,true)
end
