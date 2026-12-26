# Risk-sensitive tabular prediction and control, using a single level per table.
export expectile_td_update!, expectile_q_update!, expectile_sarsa_update!

function _expectile_step!(agent::TabularAgent{S}, state::S, action, reward, next_state,
                          next_action, terminated, level, greedy) where {S}
    τ = Float64(level)
    0 < τ < 1 || throw(ArgumentError("expectile must lie strictly between zero and one"))
    action isa Bool && throw(ArgumentError("action must be a non-Boolean integer"))
    checkbounds(1:agent.n_actions, action)
    α, γ = Float64(agent.learning_rate), Float64(agent.discount)
    0 <= α <= 1 && 0 <= γ <= 1 || throw(ArgumentError("invalid learning rate or discount"))
    target = Float64(_finite_float32("reward", reward))
    row = get(agent.q, state, nothing)
    old = row === nothing ? 0.0 : Float64(row[action])
    isfinite(old) || throw(ArgumentError("current estimate must be finite"))

    # Decide whether to read either successor field before validating it.
    bootstrap = !terminated && γ > 0
    if bootstrap
        next_state isa S || throw(ArgumentError("invalid next state type"))
        if !greedy
            next_action isa Integer && !(next_action isa Bool) ||
                throw(ArgumentError("expected a successor action index"))
            checkbounds(1:agent.n_actions, next_action)
        end
        values = get(agent.q, next_state, nothing)
        if values !== nothing
            value = greedy ? maximum(values) : values[next_action]
            isfinite(value) || throw(ArgumentError("bootstrap estimate must be finite"))
            target += γ * value
        end
    end

    # Normalize both slopes by the same constant. This preserves the expectile
    # fixed point, bounds the step by α, and recovers ordinary TD at τ = 1/2.
    δ = target - old
    rate = α * ((δ >= 0 ? τ : 1-τ) / max(τ, 1-τ))
    updated = _finite_float32("updated estimate", (1-rate)*old + rate*target)
    bootstrap && q_values!(agent, next_state)
    q_values!(agent, state)[action] = updated
    return δ
end

"""
    expectile_td_update!(agent, state, reward, next_state, terminated; expectile=0.5)

Estimate the conditional expectile of one-step TD targets under a fixed policy.
Use a one-action TabularAgent, with the value in column 1 of each state's row.
For τ = expectile and signed TD error δ, move towards the target at rate
learning_rate * (δ ≥ 0 ? τ : 1-τ) / max(τ, 1-τ). Return δ before the update.

Train a separate table for each level. The recursion nests conditional
expectiles, which need not equal the expectile of the full episode return.
A terminal or zero discount ignores the successor. A truncation that should
bootstrap must supply the final observation with terminated=false.
"""
function expectile_td_update!(agent::TabularAgent, state, reward::Real, next_state,
                              terminated::Bool; expectile::Real=0.5)
    agent.n_actions == 1 || throw(ArgumentError("TD prediction needs a one-action table"))
    return _expectile_step!(agent, state, 1, reward, next_state, 1, terminated, expectile, false)
end

"""
    expectile_q_update!(agent, state, action, reward, next_state, terminated; expectile=0.5)

Off-policy expectile Q-learning. The target uses the largest next-state
estimate. Apply the asymmetric step in expectile_td_update! and return
the signed TD error. At level 0.5 this is ordinary Q-learning.
"""
function expectile_q_update!(agent::TabularAgent, state, action::Integer, reward::Real,
                             next_state, terminated::Bool; expectile::Real=0.5)
    return _expectile_step!(agent, state, action, reward, next_state, nothing, terminated,
                            expectile, true)
end

"""
    expectile_sarsa_update!(agent, state, action, reward, next_state, next_action,
                            terminated; expectile=0.5)

On-policy expectile SARSA. Bootstrap from the action actually sampled at the
next state. Apply the asymmetric step in expectile_td_update! and return
the signed TD error. At level 0.5 this is ordinary SARSA.
"""
function expectile_sarsa_update!(agent::TabularAgent, state, action::Integer, reward::Real,
                                 next_state, next_action, terminated::Bool; expectile::Real=0.5)
    return _expectile_step!(agent, state, action, reward, next_state, next_action,
                            terminated, expectile, false)
end
