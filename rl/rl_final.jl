module JuliaFunRL

import Flux
import LinearAlgebra
using LinearAlgebra: dot
using NNlib: logsoftmax, logsigmoid, softmax
using Random
using Statistics: mean

include(joinpath(@__DIR__, "..", "shared", "returns.jl"))
include(joinpath(@__DIR__, "..", "shared", "policy_terms.jl"))
include(joinpath(@__DIR__, "..", "shared", "categorical_projection.jl"))

export GridWorld,
    reset!,
    step!,
    TabularAgent,
    q_values!,
    select_action,
    q_learning_update!,
    sarsa_update!,
    expected_sarsa_update!,
    DynaQModel,
    dyna_q_update!,
    DoubleQAgent,
    double_q_values,
    double_q_update!,
    SweepingModel,
    prioritized_sweeping_update!,
    sweep!,
    FiniteMDP,
    policy_evaluation,
    value_iteration,
    policy_iteration,
    soft_value_iteration,
    backward_induction,
    off_policy_estimate,
    TabularDataset,
    fitted_q_evaluation,
    fitted_q_iteration,
    kl_regularized_iteration,
    spibb,
    policy_gradient,
    policy_hessian_vector,
    natural_policy_step,
    tabular_trpo,
    adapt_policy,
    meta_policy_gradient,
    meta_policy_update!,
    RL2Policy,
    rl2_step,
    rl2_logits,
    rl2_loss,
    rl2_update!,
    cem_plan,
    mppi_plan,
    uct_search,
    puct_search,
    alphazero_selfplay,
    alphazero_loss,
    alphazero_update!,
    smdp_q_update!,
    intra_option_update!,
    OptionCriticAgent,
    option_policy,
    option_termination,
    select_option,
    option_action,
    next_option,
    option_critic_gradients,
    option_critic_update!,
    MonteCarloControl,
    mc_update!,
    weighted_mc_update!,
    TraceControl,
    sarsa_lambda_update!,
    watkins_q_lambda_update!,
    UCB1,
    LinUCB,
    LinearThompson,
    contextual_scores,
    BernoulliThompson,
    EXP3,
    bandit_update!,
    bandit_probabilities,
    Transition,
    ReplayBuffer,
    PrioritizedReplayBuffer,
    IndexedReplayBuffer,
    NStepAccumulator,
    prefill!,
    sample_batch,
    sample_batch!,
    update_priorities!,
    DuelingNetwork,
    NoisyDense,
    reset_noise!,
    enable_noise!,
    ActorCriticNetwork,
    build_mlp,
    hard_update!,
    polyak_update!,
    epsilon_schedule,
    exponential_epsilon_schedule,
    epsilon_greedy,
    gather_actions,
    huber_loss,
    dqn_targets,
    dqn_loss,
    td_errors,
    DQNConfig,
    dqn_update!,
    RecurrentQNetwork,
    RecurrentSequence,
    recurrent_dqn_targets,
    recurrent_dqn_update!,
    recurrent_dqn_replay_update!,
    DecisionTransformer,
    decision_transformer_logits,
    decision_transformer_action,
    decision_transformer_loss,
    decision_transformer_update!,
    c51_expected_values,
    c51_projection,
    c51_loss,
    RainbowNetwork,
    rainbow_targets,
    rainbow_update!,
    rainbow_replay_update!,
    quantile_expected_values,
    quantile_huber_loss,
    quantile_dqn_targets,
    quantile_dqn_loss,
    quantile_dqn_update!,
    IQNNetwork,
    iqn_values,
    iqn_loss,
    iqn_targets,
    iqn_update!,
    FQFNetwork,
    fqf_fractions,
    fqf_values,
    fqf_fraction_loss,
    fqf_targets,
    fqf_update!,
    bc_loss,
    bc_actions,
    bc_update!,
    bcq_actions,
    bcq_targets,
    bcq_update!,
    cql_loss,
    cql_update!,
    expectile_loss,
    iql_loss,
    iql_update!,
    continuous_offline_action,
    continuous_offline_logprobs,
    continuous_iql_loss,
    continuous_iql_update!,
    continuous_awac_loss,
    continuous_awac_update!,
    soft_q_targets,
    soft_q_update!,
    sqil_batch,
    sqil_update!,
    gail_rewards,
    gail_update!,
    VDNMixer,
    QMIXMixer,
    agent_values,
    decentralized_actions,
    joint_action_values,
    value_decomposition_targets,
    value_decomposition_update!,
    mappo_loss,
    mappo_update!,
    coma_action_values,
    coma_advantages,
    coma_loss,
    coma_update!,
    maddpg_actions,
    maddpg_targets,
    maddpg_actor_loss,
    maddpg_update!,
    discrete_sac_loss,
    discrete_sac_update!,
    awac_loss,
    awac_update!,
    discounted_returns,
    n_step_returns,
    normalize_advantages,
    generalized_advantages,
    explained_variance,
    approximate_kl,
    policy_clip_fraction,
    importance_sampling_ratio,
    clipped_importance_ratio,
    action_logprobs,
    categorical_entropy,
    sample_categorical,
    reinforce_loss,
    actor_critic_loss,
    vtrace_targets,
    vtrace_update!,
    ppo_loss,
    ppo_update!,
    continuous_ppo_sample,
    continuous_ppo_logprobs,
    continuous_ppo_loss,
    continuous_ppo_update!,
    rnd_bonus,
    rnd_update!,
    icm_bonus,
    icm_update!,
    retrace_targets,
    acer_loss,
    OUNoise,
    sample_noise!,
    ddpg_targets,
    ddpg_actor_loss,
    ddpg_critic_loss,
    TD3Agent,
    td3_action,
    td3_targets,
    td3_update!,
    td3_bc_loss,
    td3_bc_update!,
    SACAgent,
    sac_action,
    sac_sample,
    sac_targets,
    sac_update!,
    sac_temperature,
    continuous_cql_penalty,
    continuous_cql_update!,
    ContinuousBCQAgent,
    continuous_bcq_vae_loss,
    continuous_bcq_candidates,
    continuous_bcq_action,
    continuous_bcq_update!,
    continuous_sqil_batch,
    continuous_sqil_update!,
    continuous_gail_rewards,
    continuous_gail_update!,
    MBPOEnsemble,
    mbpo_nll,
    mbpo_fit!,
    mbpo_rollout,
    mbpo_update!,
    conjugate_gradient,
    backtracking_line_search,
    dpo_loss,
    grpo_advantages,
    grpo_loss

const GRID_ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# Subtract before temperature scaling to retain small differences. When
# opposite signs overflow the subtraction, divide each operand first.
function _scaled_gap(x,y,temperature)
    gap = x-y
    return isfinite(gap) || !isfinite(x) ? gap/temperature : x/temperature - y/temperature
end

function _probability(name::AbstractString, value::Real; closed_upper::Bool = true)
    valid = isfinite(value) && value >= 0 && (closed_upper ? value <= 1 : value < 1)
    interval = closed_upper ? "[0, 1]" : "[0, 1)"
    valid || throw(ArgumentError("$name must be in $interval"))
    return Float32(value)
end

function _positive_integer(name::AbstractString, value::Integer)
    !(value isa Bool) && 1 <= value <= typemax(Int) ||
        throw(ArgumentError("$name must be a positive platform integer"))
    return Int(value)
end

function _finite_float32(name::AbstractString, value::Real)
    isfinite(value) || throw(ArgumentError("$name must be finite"))
    converted = Float32(value)
    isfinite(converted) || throw(ArgumentError("$name must remain finite in Float32"))
    return converted
end

function _episode_flags(name::AbstractString, values)
    all(value -> value isa Real && (value == 0 || value == 1), values) ||
        throw(ArgumentError("$name must contain boolean or zero/one flags"))
    return values .== 1
end

"""Small deterministic grid environment used by the tabular examples."""
mutable struct GridWorld
    position::Tuple{Int,Int}
    start::Tuple{Int,Int}
    size::Tuple{Int,Int}
    goal::Tuple{Int,Int}
    trap::Union{Nothing,Tuple{Int,Int}}
    step_reward::Float32
    goal_reward::Float32
    trap_reward::Float32
end

function GridWorld(;
    size::Tuple{Int,Int} = (4, 4),
    start::Tuple{Int,Int} = (1, 1),
    goal::Tuple{Int,Int} = size,
    trap::Union{Nothing,Tuple{Int,Int}} = (2, 2),
    step_reward::Real = -0.1,
    goal_reward::Real = 10,
    trap_reward::Real = -10,
)
    all(>(0), size) || throw(ArgumentError("grid dimensions must be positive"))
    inside(position) = 1 <= position[1] <= size[1] && 1 <= position[2] <= size[2]
    inside(start) || throw(ArgumentError("start must be inside the grid"))
    inside(goal) || throw(ArgumentError("goal must be inside the grid"))
    trap === nothing || inside(trap) || throw(ArgumentError("trap must be inside the grid"))
    start != goal || throw(ArgumentError("start and goal must differ"))
    trap === nothing || trap != goal || throw(ArgumentError("trap and goal must differ"))
    rewards = Float32.((step_reward, goal_reward, trap_reward))
    all(isfinite, rewards) || throw(ArgumentError("environment rewards must be finite"))
    return GridWorld(start, start, size, goal, trap, rewards...)
end

function reset!(environment::GridWorld)
    environment.position = environment.start
    return environment.position
end

function step!(environment::GridWorld, action::Integer)
    1 <= action <= length(GRID_ACTIONS) || throw(BoundsError(GRID_ACTIONS, action))
    action isa Bool && throw(ArgumentError("action must be a non-Boolean integer"))
    movement = GRID_ACTIONS[action]
    # Check the requested direction before adding one at typemax(Int).
    advance(x,d,bound) = d>0 ? (x<bound ? x+1 : x) : max(1,x+d)
    row = advance(environment.position[1],movement[1],environment.size[1])
    column = advance(environment.position[2],movement[2],environment.size[2])
    environment.position = (row, column)
    if environment.position == environment.goal
        return environment.position, environment.goal_reward, true
    elseif environment.trap !== nothing && environment.position == environment.trap
        return environment.position, environment.trap_reward, true
    end
    return environment.position, environment.step_reward, false
end

mutable struct TabularAgent{S,R<:AbstractRNG}
    q::Dict{S,Vector{Float32}}
    learning_rate::Float32
    discount::Float32
    epsilon::Float32
    n_actions::Int
    rng::R
end

function TabularAgent(
    ::Type{S} = Tuple{Int,Int};
    learning_rate::Real = 0.1,
    discount::Real = 0.99,
    epsilon::Real = 0.1,
    n_actions::Integer = 4,
    rng::AbstractRNG = Random.default_rng(),
) where {S}
    learning_rate = _probability("learning_rate", learning_rate)
    discount = _probability("discount", discount)
    epsilon = _probability("epsilon", epsilon)
    n_actions = _positive_integer("n_actions", n_actions)
    return TabularAgent(Dict{S,Vector{Float32}}(), learning_rate, discount, epsilon, n_actions, rng)
end

function q_values!(agent::TabularAgent{S}, state::S) where {S}
    return get!(agent.q, state) do
        zeros(Float32, agent.n_actions)
    end
end

function select_action(agent::TabularAgent, state; explore::Bool = true)
    values = q_values!(agent, state)
    if explore && rand(agent.rng) < agent.epsilon
        return rand(agent.rng, eachindex(values))
    end
    best = maximum(values)
    ties = findall(==(best), values)
    return rand(agent.rng, ties)
end

# The tabular methods use the same bounded interpolation. Keep the signed
# TD error in Float64 because two finite Float32 endpoints can be farther
# apart than the Float32 range. Validate before inserting or mutating rows.
function _tabular_update!(agent::TabularAgent{S}, state::S, action, reward,
                          next_state, next_action, terminated;
                          expected=false, evaluation=agent.q) where {S}
    action isa Bool && throw(ArgumentError("action must be a non-Boolean integer"))
    checkbounds(1:agent.n_actions, action)
    target = Float64(_finite_float32("reward",reward))
    current = get(agent.q,state,nothing)
    old = current === nothing ? 0.0 : Float64(current[action])
    isfinite(old) || throw(ArgumentError("current Q value must be finite"))
    bootstrap = !terminated && !iszero(agent.discount)
    if bootstrap
        next_state isa S || throw(ArgumentError("invalid next state type"))
        if next_action !== nothing
            next_action isa Bool && throw(ArgumentError("next action must be a non-Boolean integer"))
            checkbounds(1:agent.n_actions,next_action)
        end
        row = get(evaluation,next_state,nothing)
        if row !== nothing
            value = if expected
                # Uniform exploration and equal-probability greedy ties.
                epsilon = Float64(agent.epsilon)
                (1-epsilon)*maximum(row) + epsilon*(sum(Float64,row)/length(row))
            else
                next_action === nothing ? maximum(row) : row[next_action]
            end
            target += Float64(agent.discount)*value
        end
    end
    alpha = Float64(agent.learning_rate)
    updated = _finite_float32("updated Q value",(1-alpha)*old+alpha*target)
    bootstrap && q_values!(agent,next_state)
    q_values!(agent,state)[action] = updated
    return target-old
end

function q_learning_update!(agent::TabularAgent, state, action::Integer, reward::Real,
                            next_state, terminated::Bool)
    return _tabular_update!(agent,state,action,reward,next_state,nothing,terminated)
end

function sarsa_update!(agent::TabularAgent, state, action::Integer, reward::Real,
                       next_state, next_action::Integer, terminated::Bool)
    return _tabular_update!(agent,state,action,reward,next_state,next_action,terminated)
end

include("planning.jl")
include("traces.jl")
include("bandits.jl")

struct Transition{S}
    state::S
    action::Int
    reward::Float32
    next_state::S
    terminated::Bool
    n_steps::Int
end

function Transition(
    state::S,
    action::Integer,
    reward::Real,
    next_state::S,
    terminated::Bool;
    n_steps::Integer = 1,
) where {S}
    _positive_integer("action", action)
    reward_value = _finite_float32("reward", reward)
    n_steps = _positive_integer("n_steps", n_steps)
    return Transition{S}(state, Int(action), reward_value, next_state, terminated, n_steps)
end

mutable struct ReplayBuffer{T,R<:AbstractRNG}
    storage::Vector{T}
    capacity::Int
    next_index::Int
    rng::R
end

function ReplayBuffer{T}(capacity::Integer; rng::AbstractRNG = Random.default_rng()) where {T}
    return ReplayBuffer(T[], _positive_integer("capacity", capacity), 1, rng)
end

Base.length(buffer::ReplayBuffer) = length(buffer.storage)
Base.isempty(buffer::ReplayBuffer) = isempty(buffer.storage)

function prefill!(buffer, transitions)
    for transition in transitions
        push!(buffer, transition)
    end
    return buffer
end

function Base.push!(buffer::ReplayBuffer{T}, item::T) where {T}
    if length(buffer.storage) < buffer.capacity
        push!(buffer.storage, item)
    else
        buffer.storage[buffer.next_index] = item
    end
    buffer.next_index = mod1(buffer.next_index + 1, buffer.capacity)
    return buffer
end

function sample_batch(buffer::ReplayBuffer, batch_size::Integer)
    batch_size = _positive_integer("batch_size", batch_size)
    length(buffer) >= batch_size || throw(ArgumentError("not enough replay samples"))
    indices = rand(buffer.rng, eachindex(buffer.storage), batch_size)
    return buffer.storage[indices]
end

function _check_replay_outputs(buffer, samples, indices)
    n = _positive_integer("batch_size", length(samples))
    length(indices) == n || throw(DimensionMismatch("replay outputs must have equal lengths"))
    n <= length(buffer) || throw(ArgumentError("not enough replay samples"))
    (Base.mightalias(samples, buffer.storage) || Base.mightalias(indices, buffer.storage)) &&
        throw(ArgumentError("output aliases replay storage"))
    Base.mightalias(samples, indices) && throw(ArgumentError("replay outputs must not alias"))
end

function _check_replay_outputs(buffer, samples, indices, weights)
    length(weights) == length(samples) || throw(DimensionMismatch("replay outputs must have equal lengths"))
    _check_replay_outputs(buffer, samples, indices)
    Base.mightalias(weights, buffer.storage) && throw(ArgumentError("output aliases replay storage"))
    (Base.mightalias(samples, weights) || Base.mightalias(indices, weights)) &&
        throw(ArgumentError("replay outputs must not alias"))
end

"""
    sample_batch!(samples::Vector{T}, indices::Vector{Int}, buffer::ReplayBuffer{T})

Draw uniformly with replacement into two disjoint vectors of equal positive
length. Return the vectors `(samples, indices)`, with the same items and random
stream as `sample_batch(buffer, length(samples))` and their physical slots.
Neither output may alias replay storage.
"""
function sample_batch!(samples::Vector{T}, indices::Vector{Int}, buffer::ReplayBuffer{T}) where {T}
    _check_replay_outputs(buffer, samples, indices)
    rand!(buffer.rng, indices, eachindex(buffer.storage))
    for j in eachindex(indices)
        samples[j] = buffer.storage[indices[j]]
    end
    return samples, indices
end

mutable struct PrioritizedReplayBuffer{T,R<:AbstractRNG}
    storage::Vector{T}
    priorities::Vector{Float32}
    capacity::Int
    next_index::Int
    alpha::Float32
    epsilon::Float32
    rng::R
end

function _replay_settings(capacity, alpha, epsilon)
    capacity = _positive_integer("capacity", capacity)
    alpha >= 0 && isfinite(alpha) || throw(ArgumentError("alpha must be finite and nonnegative"))
    epsilon > 0 && isfinite(epsilon) || throw(ArgumentError("epsilon must be finite and positive"))
    alpha, epsilon = Float32(alpha), Float32(epsilon)
    isfinite(alpha) || throw(ArgumentError("alpha must remain finite in Float32"))
    isfinite(epsilon) && epsilon > 0 || throw(ArgumentError("epsilon must remain finite and positive in Float32"))
    return capacity, alpha, epsilon
end

function PrioritizedReplayBuffer{T}(
    capacity::Integer;
    alpha::Real = 0.6,
    epsilon::Real = 1.0f-5,
    rng::AbstractRNG = Random.default_rng(),
) where {T}
    capacity, alpha, epsilon = _replay_settings(capacity, alpha, epsilon)
    return PrioritizedReplayBuffer(T[], Float32[], capacity, 1, alpha, epsilon, rng)
end

Base.length(buffer::PrioritizedReplayBuffer) = length(buffer.storage)
Base.isempty(buffer::PrioritizedReplayBuffer) = isempty(buffer.storage)

function _replay_priority(error, epsilon)
    isfinite(error) || throw(ArgumentError("priority errors must be finite"))
    value = Float32(abs(float(error)) + epsilon)
    isfinite(value) && value > 0 || throw(ArgumentError("priority must remain finite and positive in Float32"))
    return value
end

function Base.push!(buffer::PrioritizedReplayBuffer{T}, item::T; priority::Union{Nothing,Real} = nothing) where {T}
    value = if priority === nothing
        isempty(buffer.priorities) ? 1.0f0 : maximum(buffer.priorities)
    else
        _replay_priority(priority, buffer.epsilon)
    end
    isfinite(value) && value > 0 || throw(ArgumentError("priority must be finite and positive"))
    if length(buffer.storage) < buffer.capacity
        push!(buffer.storage, item)
        push!(buffer.priorities, value)
    else
        buffer.storage[buffer.next_index] = item
        buffer.priorities[buffer.next_index] = value
    end
    buffer.next_index = mod1(buffer.next_index + 1, buffer.capacity)
    return buffer
end

function sample_categorical(rng::AbstractRNG, probabilities::AbstractVector{<:Real})
    isempty(probabilities) && throw(ArgumentError("probabilities cannot be empty"))
    all(value -> isfinite(value) && value >= 0, probabilities) || throw(ArgumentError(
        "probabilities must be finite and nonnegative",
    ))
    largest_weight = maximum(probabilities)
    largest_weight > 0 || throw(ArgumentError("at least one probability must be positive"))
    # Normalize by the largest weight before summing: finite weights can have
    # an overflowing total (including integer weights). Accumulate low-precision
    # inputs in Float64 without losing BigFloat precision.
    T = promote_type(Float64, typeof(float(largest_weight)))
    scale = T(largest_weight)
    total = sum(value -> T(value) / scale, probabilities)
    threshold = rand(rng) * total
    cumulative = zero(T)
    last_positive = firstindex(probabilities)
    for index in eachindex(probabilities)
        weight = T(probabilities[index]) / scale
        weight > 0 && (last_positive = index)
        cumulative += weight
        threshold < cumulative && return index
    end
    # Sum and cumulative may round differently; never fall back to zero mass.
    return last_positive
end

sample_categorical(probabilities::AbstractVector{<:Real}) =
    sample_categorical(Random.default_rng(), probabilities)

# Compute masses lazily so cumsum! retains Base's pairwise summation order
# without materializing log-priorities, scaled logs or unnormalized masses.
struct _ReplayMasses <: AbstractVector{Float64}
    priorities::Vector{Float32}
    alpha::Float64
    log_peak::Float64
end

Base.size(m::_ReplayMasses) = size(m.priorities)
Base.IndexStyle(::Type{_ReplayMasses}) = IndexLinear()
@inline _log_mass(m::_ReplayMasses, priority) = m.alpha * (log(Float64(priority)) - m.log_peak)
@inline Base.getindex(m::_ReplayMasses, i::Int) = exp(_log_mass(m, m.priorities[i]))

function sample_batch(buffer::PrioritizedReplayBuffer{T}, batch_size::Integer; beta::Real = 0.4) where {T}
    batch_size = _positive_integer("batch_size", batch_size)
    length(buffer) >= batch_size || throw(ArgumentError("not enough replay samples"))
    return sample_batch!(Vector{T}(undef, batch_size), Vector{Int}(undef, batch_size),
                         Vector{Float32}(undef, batch_size), buffer; beta)
end

"""
    sample_batch!(samples, indices, weights, buffer::PrioritizedReplayBuffer; beta=0.4, cdf=...)

Fill and return equally sized sample, slot and Float32 importance weight vectors.
Pass a disjoint `Vector{Float64}` as `cdf` to reuse scratch space across calls.
Only its first `length(buffer)` entries are used. By default a new CDF is
allocated. Validation errors leave all arrays and the random stream unchanged.
"""
function sample_batch!(samples::Vector{T}, indices::Vector{Int}, weights::Vector{Float32},
                       buffer::PrioritizedReplayBuffer{T}; beta::Real=0.4,
                       cdf::Vector{Float64}=Vector{Float64}(undef, length(buffer))) where {T}
    _check_replay_outputs(buffer, samples, indices, weights)
    length(cdf) >= length(buffer) || throw(DimensionMismatch("CDF workspace too small for replay"))
    length(buffer.priorities) == length(buffer) || throw(DimensionMismatch("missing replay priorities"))
    (Base.mightalias(buffer.priorities, samples) || Base.mightalias(buffer.priorities, indices) ||
     Base.mightalias(buffer.priorities, weights)) && throw(ArgumentError("output aliases priorities"))
    (Base.mightalias(cdf, buffer.priorities) || Base.mightalias(cdf, buffer.storage) ||
     Base.mightalias(cdf, samples) || Base.mightalias(cdf, indices) || Base.mightalias(cdf, weights)) &&
        throw(ArgumentError("CDF workspace must not alias replay storage or outputs"))
    beta = _probability("beta", beta)
    isfinite(buffer.alpha) && buffer.alpha >= 0 || throw(ArgumentError("alpha must be finite and nonnegative"))
    all(value -> isfinite(value) && value > 0, buffer.priorities) ||
        throw(ArgumentError("stored priorities must be finite and positive"))
    # Subtract the largest log-priority before exponentiation: even positive
    # finite Float32 priorities can overflow when raised to alpha or summed.
    masses = _ReplayMasses(buffer.priorities, Float64(buffer.alpha), log(Float64(maximum(buffer.priorities))))
    cumulative = cumsum!(view(cdf, 1:length(buffer)), masses)
    total = last(cumulative)
    last_positive = findlast(>(0), masses)
    pmin = Inf32
    for j in eachindex(indices)
        slot = min(searchsortedlast(cumulative, rand(buffer.rng) * total) + 1, last_positive)
        indices[j] = slot
        samples[j] = buffer.storage[slot]
        pmin = min(pmin, buffer.priorities[slot])
    end
    # The largest importance weight occurs at the smallest sampled priority.
    # Recompute just the sampled logs to preserve log-space normalization.
    max_log_weight = -Float64(beta) * _log_mass(masses, pmin)
    for j in eachindex(weights)
        log_weight = -Float64(beta) * _log_mass(masses, buffer.priorities[indices[j]])
        weights[j] = Float32(exp(log_weight - max_log_weight))
    end
    return samples, indices, weights
end

function _priority_updates(slots, epsilon, indices, td_errors)
    length(indices) == length(td_errors) || throw(DimensionMismatch(
        "indices and td_errors must have equal lengths",
    ))
    return map(zip(indices, td_errors)) do (index, error)
        index isa Integer && !(index isa Bool) ||
            throw(ArgumentError("priority indices must be non-Boolean scalar integers"))
        checkbounds(slots, index)
        return Int(index), _replay_priority(error, epsilon)
    end
end

function update_priorities!(buffer::PrioritizedReplayBuffer, indices, td_errors)
    updates = _priority_updates(buffer.priorities, buffer.epsilon, indices, td_errors)
    # Validate the entire request before committing any changes, including
    # representability after conversion to the buffer's stored priority type.
    for (index, value) in updates
        buffer.priorities[index] = value
    end
    return buffer
end

include("indexed_replay.jl")

mutable struct NStepAccumulator{S}
    queue::Vector{Transition{S}}
    n::Int
    discount::Float32
end

function NStepAccumulator{S}(n::Integer, discount::Real = 0.99) where {S}
    return NStepAccumulator(Transition{S}[], _positive_integer("n", n), _probability("discount", discount))
end

# Keep an error-free floating-point expansion of the discounted rewards.
# A single correction is insufficient when several large scales cancel.
# Float64 work also prevents Float32 overflow/discount underflow before the
# final Float32 return is formed.
function _add_reward!(partials::Vector{Float64}, term::Float64)
    iszero(term) && return partials
    value = term
    index = 1
    for partial in partials
        if abs(value) < abs(partial)
            value, partial = partial, value
        end
        combined = value + partial
        remainder = partial - (combined - value)
        if !iszero(remainder)
            partials[index] = remainder
            index += 1
        end
        value = combined
    end
    resize!(partials, index)
    partials[index] = value
    return partials
end

_reward_total(partials::Vector{Float64}) = isempty(partials) ? 0.0 : sum(partials)

function _aggregate_first(accumulator::NStepAccumulator; offset::Int=0, appended=nothing)
    source = appended === nothing ? accumulator.queue :
        Iterators.flatten((accumulator.queue, (appended,)))
    window = Iterators.take(Iterators.drop(source, offset), accumulator.n)
    first_transition = first(window)
    partials = Float64[]
    discount = 1.0
    last_transition = first_transition
    steps = 0
    for transition in window
        value = _finite_float32("reward", transition.reward)
        _add_reward!(partials, discount * Float64(value))
        steps += 1
        last_transition = transition
        transition.terminated && break
        discount *= Float64(accumulator.discount)
    end
    return Transition(
        first_transition.state,
        first_transition.action,
        _reward_total(partials),
        last_transition.next_state,
        last_transition.terminated;
        n_steps = steps,
    )
end

"""
    push!(accumulator::NStepAccumulator, transition; truncated=false) -> Vector{Transition}

Queue a one-step transition and return the n-step transitions now complete.
Pass `truncated=true` for the last step of an episode that ended by a time limit
rather than termination: the remaining shorter windows are emitted as
non-terminal transitions (they bootstrap from that step's `next_state`) and the
queue is emptied, so they are never combined with the next episode's steps.
"""
function Base.push!(
    accumulator::NStepAccumulator{S},
    transition::Transition{S};
    truncated::Bool = false,
) where {S}
    transition.n_steps == 1 || throw(ArgumentError("n-step accumulator accepts one-step transitions"))
    transition.action > 0 || throw(ArgumentError("action must be positive"))
    _finite_float32("reward", transition.reward)
    _positive_integer("n", accumulator.n)
    _probability("discount", accumulator.discount)
    flush = transition.terminated || truncated
    size_after = length(accumulator.queue) + 1
    count = flush ? size_after : (size_after >= accumulator.n ? 1 : 0)
    # Compute every emitted target before mutating the queue. A failing window
    # must not append a bad transition or partially flush a valid episode.
    emitted = Transition{S}[]
    for offset in 0:(count - 1)
        push!(emitted, _aggregate_first(accumulator; offset, appended=transition))
    end
    if flush
        empty!(accumulator.queue)
    else
        push!(accumulator.queue, transition)
        !isempty(emitted) && popfirst!(accumulator.queue)
    end
    return emitted
end

function build_mlp(input_dim::Integer, hidden_dims, output_dim::Integer; activation = Flux.relu)
    input_dim = _positive_integer("input_dim", input_dim)
    output_dim = _positive_integer("output_dim", output_dim)
    hidden = Int[_positive_integer("hidden dimension", dimension) for dimension in hidden_dims]
    dimensions = [input_dim; hidden; output_dim]
    layers = Any[]
    for index in 1:(length(dimensions)-1)
        sigma = index == length(dimensions) - 1 ? identity : activation
        push!(layers, Flux.Dense(dimensions[index], dimensions[index+1], sigma))
    end
    return Flux.Chain(layers...)
end

struct DuelingNetwork{F,V,A}
    features::F
    value::V
    advantage::A
end

Flux.@layer DuelingNetwork

function DuelingNetwork(input_dim::Integer, n_actions::Integer; hidden_dim::Integer = 128)
    input_dim = _positive_integer("input_dim", input_dim)
    n_actions = _positive_integer("n_actions", n_actions)
    hidden_dim = _positive_integer("hidden_dim", hidden_dim)
    return DuelingNetwork(
        build_mlp(input_dim, (hidden_dim,), hidden_dim),
        build_mlp(hidden_dim, (hidden_dim,), 1),
        build_mlp(hidden_dim, (hidden_dim,), n_actions),
    )
end

function (model::DuelingNetwork)(state)
    features = model.features(state)
    value = model.value(features)
    advantage = model.advantage(features)
    return value .+ advantage .- mean(advantage; dims = 1)
end

struct NoisyDense{W,B,F}
    weight_mu::W
    weight_sigma::W
    bias_mu::B
    bias_sigma::B
    weight_epsilon::W
    bias_epsilon::B
    activation::F
    noise_enabled::Base.RefValue{Bool}
end

Flux.@layer NoisyDense trainable=(weight_mu, weight_sigma, bias_mu, bias_sigma)

function NoisyDense(
    input_dim::Integer,
    output_dim::Integer,
    activation = identity;
    sigma::Real = 0.5,
    rng::AbstractRNG = Random.default_rng(),
)
    input_dim = _positive_integer("input_dim", input_dim)
    output_dim = _positive_integer("output_dim", output_dim)
    sigma > 0 && isfinite(sigma) || throw(ArgumentError("sigma must be finite and positive"))
    bound = Float32(inv(sqrt(input_dim)))
    weight_mu = rand(rng, Float32, output_dim, input_dim) .* (2bound) .- bound
    bias_mu = rand(rng, Float32, output_dim) .* (2bound) .- bound
    weight_sigma = fill(Float32(sigma / sqrt(input_dim)), output_dim, input_dim)
    bias_sigma = fill(Float32(sigma / sqrt(output_dim)), output_dim)
    layer = NoisyDense(
        weight_mu,
        weight_sigma,
        bias_mu,
        bias_sigma,
        zeros(Float32, output_dim, input_dim),
        zeros(Float32, output_dim),
        activation,
        Ref(true),
    )
    reset_noise!(layer; rng = rng)
    return layer
end

_factorized_noise(value) = sign(value) * sqrt(abs(value))

function reset_noise!(layer::NoisyDense; rng::AbstractRNG = Random.default_rng())
    output_dim, input_dim = size(layer.weight_mu)
    input_noise = _factorized_noise.(randn(rng, Float32, input_dim))
    output_noise = _factorized_noise.(randn(rng, Float32, output_dim))
    layer.weight_epsilon .= output_noise * input_noise'
    layer.bias_epsilon .= output_noise
    return layer
end

function reset_noise!(model::Flux.Chain; rng::AbstractRNG = Random.default_rng())
    for layer in model.layers
        layer isa NoisyDense && reset_noise!(layer; rng = rng)
    end
    return model
end

function enable_noise!(layer::NoisyDense, enabled::Bool)
    layer.noise_enabled[] = enabled
    return layer
end

function enable_noise!(model::Flux.Chain, enabled::Bool)
    for layer in model.layers
        layer isa NoisyDense && enable_noise!(layer, enabled)
    end
    return model
end

function (layer::NoisyDense)(input)
    if layer.noise_enabled[]
        weight = layer.weight_mu .+ layer.weight_sigma .* layer.weight_epsilon
        bias = layer.bias_mu .+ layer.bias_sigma .* layer.bias_epsilon
        return layer.activation.(weight * input .+ bias)
    end
    return layer.activation.(layer.weight_mu * input .+ layer.bias_mu)
end

struct ActorCriticNetwork{B,A,C}
    body::B
    actor::A
    critic::C
end

Flux.@layer ActorCriticNetwork

function ActorCriticNetwork(input_dim::Integer, n_actions::Integer; hidden_dim::Integer = 128)
    input_dim = _positive_integer("input_dim", input_dim)
    n_actions = _positive_integer("n_actions", n_actions)
    hidden_dim = _positive_integer("hidden_dim", hidden_dim)
    body = Flux.Chain(Flux.Dense(input_dim, hidden_dim, Flux.relu))
    return ActorCriticNetwork(body, Flux.Dense(hidden_dim, n_actions), Flux.Dense(hidden_dim, 1))
end

function (model::ActorCriticNetwork)(states)
    features = model.body(states)
    return (logits = model.actor(features), values = vec(model.critic(features)))
end

function hard_update!(target, source)
    # Flux traverses and writes leaves in order. Use a staged copy so a
    # mismatch in a late layer cannot leave the live model partly updated.
    staged = deepcopy(target)
    Flux.loadmodel!(staged, source)
    all(p -> all(isfinite,p), Flux.trainables(staged)) ||
        throw(ArgumentError("source parameters must be finite in the target precision"))
    Flux.loadmodel!(target, staged)
    return target
end

function polyak_update!(target, source, tau::Real)
    0 < tau <= 1 || throw(ArgumentError("tau must be in (0, 1]"))
    target_parameters = Flux.trainables(target; path=true)
    source_parameters = Flux.trainables(source; path=true)
    length(target_parameters) == length(source_parameters) || throw(DimensionMismatch(
        "target and source models have different parameter counts",
    ))
    # Stage before mutating. Source and target may even reference the same
    # two arrays in a different order.
    updates = map(target_parameters,source_parameters) do (key,dest),(other,src)
        key == other || throw(DimensionMismatch("target and source parameter paths differ"))
        size(dest) == size(src) || throw(DimensionMismatch(
            "target and source parameter shapes differ",
        ))
        result = similar(dest)
        if isone(tau)
            copyto!(result,src)
        else
            result .= (1-tau) .* dest .+ tau .* src
        end
        all(isfinite,result) || throw(ArgumentError("non-finite Polyak update"))
        result
    end
    for ((_,dest),result) in zip(target_parameters,updates)
        copyto!(dest,result)
    end
    return target
end

function epsilon_schedule(
    step::Integer;
    start::Real = 1.0,
    stop::Real = 0.05,
    decay_steps::Integer = 10_000,
)
    step >= 0 || throw(ArgumentError("step must be nonnegative"))
    start = _probability("start", start)
    stop = _probability("stop", stop)
    start >= stop || throw(ArgumentError("start must be no smaller than stop"))
    decay_steps = _positive_integer("decay_steps", decay_steps)
    step >= decay_steps && return stop
    fraction = min(Float32(step / decay_steps), 1.0f0)
    return start + fraction * (stop - start)
end

"""
    exponential_epsilon_schedule(step; start=1, stop=0.05, decay=0.995) -> Float32

Geometric exploration decay: `ε = stop + (start − stop) · decay^step`.
Always ≥ `stop`; `decay` must be in `(0, 1]`.
"""
function exponential_epsilon_schedule(
    step::Integer;
    start::Real = 1.0,
    stop::Real = 0.05,
    decay::Real = 0.995,
)
    step >= 0 || throw(ArgumentError("step must be nonnegative"))
    start = _probability("start", start)
    stop = _probability("stop", stop)
    start >= stop || throw(ArgumentError("start must be no smaller than stop"))
    (0 < decay <= 1 && isfinite(decay)) || throw(ArgumentError("decay must be in (0, 1]"))
    return Float32(stop + (start - stop) * Float32(decay)^step)
end

function epsilon_greedy(
    model,
    state,
    n_actions::Integer;
    epsilon::Real = 0.0,
    rng::AbstractRNG = Random.default_rng(),
)
    n_actions = _positive_integer("n_actions", n_actions)
    epsilon = _probability("epsilon", epsilon)
    rand(rng) < epsilon && return rand(rng, 1:n_actions)
    values = vec(model(state))
    length(values) == n_actions || throw(DimensionMismatch("model output does not match n_actions"))
    return argmax(values)
end

_batch_vector(values) = values isa Number ? [values] : vec(collect(values))

function gather_actions(values::AbstractMatrix, actions)
    flat_actions = _batch_vector(actions)
    length(flat_actions) == size(values, 2) || throw(DimensionMismatch(
        "one action is required for each batch column",
    ))
    all(action -> action isa Integer && !(action isa Bool), flat_actions) ||
        throw(ArgumentError("actions must contain non-Boolean integer indices"))
    all(action -> 1 <= action <= size(values, 1), flat_actions) ||
        throw(BoundsError(values, actions))
    Base.require_one_based_indexing(values)
    indices = CartesianIndex.(flat_actions, axes(values, 2))
    return values[indices]
end

function _nonnegative_mean(losses, normalized_weights)
    isempty(losses) && return mean(losses)
    # Ordinary reductions can overflow even when their mean is finite. Scale
    # only near that range, keeping small-loss gradients away from reciprocals
    # of tiny values. The scale cancels algebraically and need not carry AD.
    scale = Flux.Zygote.dropgrad(maximum(losses))
    if isfinite(scale) && scale > floatmax(eltype(losses)) / max(2, length(losses))
        unit_losses = losses ./ scale
        unit_mean = normalized_weights === nothing ? mean(unit_losses) :
            sum(normalized_weights .* unit_losses)
        # Roundoff can put a convex mean just above one. Correct the value
        # without changing its weighted-mean derivative.
        correction = Flux.Zygote.dropgrad(max(zero(unit_mean), unit_mean - one(unit_mean)))
        return scale * (unit_mean - correction)
    end
    return normalized_weights === nothing ? mean(losses) :
        sum(normalized_weights .* losses)
end

function huber_loss(errors; delta::Real = 1.0, weights = nothing)
    delta > 0 && isfinite(delta) || throw(ArgumentError("delta must be finite and positive"))
    flat_errors = _batch_vector(errors)
    flat_weights = weights === nothing ? nothing : _batch_vector(weights)
    if flat_weights !== nothing
        length(flat_weights) == length(flat_errors) ||
            throw(DimensionMismatch("weights must match errors"))
        all(weight -> isfinite(weight) && weight >= 0, flat_weights) ||
            throw(ArgumentError("weights must be finite and nonnegative"))
        isempty(flat_weights) && throw(ArgumentError("at least one weight must be positive"))
    end
    W = promote_type(Float64, float(eltype(flat_errors)), typeof(float(delta)),
        flat_weights === nothing ? Float64 : float(eltype(flat_weights)))
    absolute = abs.(W.(flat_errors))
    bounded = min.(absolute, W(delta))
    # This identity avoids evaluating a huge, unused squared-error branch.
    losses = bounded .* (absolute .- bounded ./ 2)
    normalized_weights = if flat_weights === nothing
        nothing
    else
        converted = W.(flat_weights)
        largest = maximum(converted)
        largest > 0 || throw(ArgumentError("at least one weight must be positive"))
        scaled = converted ./ largest
        scaled ./ sum(scaled)
    end
    return _nonnegative_mean(losses, normalized_weights)
end

function dqn_targets(
    rewards,
    terminated,
    target_next_values::AbstractMatrix;
    online_next_values::Union{Nothing,AbstractMatrix} = nothing,
    discount::Real = 0.99,
    n_steps = ones(Int, length(rewards)),
)
    batch_size = length(rewards)
    length(terminated) == batch_size || throw(DimensionMismatch("terminated must match rewards"))
    length(n_steps) == batch_size || throw(DimensionMismatch("n_steps must match rewards"))
    size(target_next_values, 2) == batch_size || throw(DimensionMismatch(
        "target next values must have one column per reward",
    ))
    discount = _probability("discount", discount)
    steps = vec(collect(n_steps))
    all(n -> n isa Integer && !(n isa Bool) && n > 0, steps) ||
        throw(ArgumentError("n_steps entries must be positive non-Boolean integers"))
    terminal = vec(collect(_episode_flags("terminated", terminated)))
    reward_values = vec(map(value -> _finite_float32("rewards", value), collect(rewards)))
    R = promote_type(Float32, eltype(target_next_values))
    W = promote_type(Float64, R)
    discounts = W(discount) .^ steps
    active = .!terminal .& !iszero(discount)

    bootstrap = if online_next_values === nothing
        vec(maximum(target_next_values; dims = 1))
    else
        size(online_next_values) == size(target_next_values) || throw(DimensionMismatch(
            "online and target next values must have equal shapes",
        ))
        all(batch -> !active[batch] || all(isfinite, view(online_next_values, :, batch)),
            eachindex(active)) || throw(ArgumentError("nonterminal online next values must be finite"))
        best_actions = [argmax(column) for column in eachcol(online_next_values)]
        gather_actions(target_next_values, best_actions)
    end
    all(i -> !active[i] || isfinite(bootstrap[i]), eachindex(bootstrap)) ||
        throw(ArgumentError("nonterminal bootstrap values must be finite"))
    # Discount the bootstrap in a wider work type before rounding the result.
    # When even that discount underflows, evaluate the combined product in log
    # space so a large finite Q value can still yield a nonzero target.
    targets = map(eachindex(reward_values)) do i
        reward = W(reward_values[i])
        !active[i] && return R(reward)
        value = W(bootstrap[i])
        discounted = if iszero(discounts[i]) && !iszero(value)
            copysign(exp(log(abs(value)) + W(steps[i]) * log(W(discount))), value)
        else
            discounts[i] * value
        end
        return R(reward + discounted)
    end
    all(isfinite, targets) || throw(ArgumentError("DQN targets must remain finite"))
    return targets
end

function dqn_loss(values::AbstractMatrix, actions, targets; weights = nothing, delta::Real = 1.0)
    errors = td_errors(values, actions, targets)
    return huber_loss(errors; delta = delta, weights = weights), errors
end

"""
Per-sample TD residuals `Q(s,a) - target`.  Used by Huber DQN loss and as the
raw signal for prioritized-replay priority updates (`|δ| + ε`).
"""
function td_errors(values::AbstractMatrix, actions, targets)
    length(targets) == size(values, 2) || throw(DimensionMismatch("targets must match batch size"))
    converted = map(value -> _finite_float32("targets", value), _batch_vector(targets))
    return gather_actions(values, actions) .- converted
end

struct DQNConfig
    discount::Float32
    double_q::Bool
    huber_delta::Float32
end

function DQNConfig(; discount::Real = 0.99, double_q::Bool = true, huber_delta::Real = 1.0)
    discount = _probability("discount", discount)
    huber_delta > 0 && isfinite(huber_delta) || throw(ArgumentError(
        "huber_delta must be finite and positive",
    ))
    stored_delta = _finite_float32("huber_delta", huber_delta)
    stored_delta > 0 || throw(ArgumentError("huber_delta must remain positive in Float32"))
    return DQNConfig(discount, double_q, stored_delta)
end

# Exactly one feature column per transition, even for a singleton batch.
_state_vector(x::AbstractArray) = vec(x)
_state_vector(x) = _batch_vector(x)

function _transition_batch(transitions)
    flat = _batch_vector(transitions)
    isempty(flat) && throw(ArgumentError("transition batch cannot be empty"))
    states = stack(_state_vector(t.state) for t in flat)
    size(states,1)>0 || throw(ArgumentError("states must contain features"))
    return (
        transitions = flat,
        states = states,
        actions = [t.action for t in flat],
        rewards = Float32[_finite_float32("rewards",t.reward) for t in flat],
        terminated = Bool[t.terminated for t in flat],
        n_steps = Int[_positive_integer("n_steps",t.n_steps) for t in flat],
    )
end

# Completely omit terminal inputs before either forward pass. A sentinel
# next state can otherwise throw in the model or affect other predictions
# through a batch-dependent layer, even if its bootstrap is masked later.
function _transition_targets(batch,online_model,target_model,config)
    targets = copy(batch.rewards)
    iszero(config.discount) && return targets
    active = findall(!,batch.terminated)
    isempty(active) && return targets
    inputs = stack(_state_vector(batch.transitions[i].next_state) for i in active)
    size(inputs,1)==size(batch.states,1) || throw(DimensionMismatch(
        "current and nonterminal next states must have the same feature count"))
    target_next = target_model(inputs)
    online_next = config.double_q ? online_model(inputs) : nothing
    bootstrapped = dqn_targets(
        batch.rewards[active],batch.terminated[active],target_next;
        online_next_values=online_next,discount=config.discount,n_steps=batch.n_steps[active],
    )
    targets[active] .= bootstrapped
    all(isfinite,targets) || throw(ArgumentError("targets must remain finite in Float32"))
    return targets
end

function dqn_update!(
    online_model,
    target_model,
    optimizer_state,
    transitions;
    config::DQNConfig = DQNConfig(),
    weights = nothing,
)
    batch = _transition_batch(transitions)
    batch_weights = weights === nothing ? nothing : _batch_vector(weights)
    batch_weights === nothing || length(batch_weights) == length(batch.actions) ||
        throw(DimensionMismatch("weights must match transition batch"))
    targets = _transition_targets(batch,online_model,target_model,config)
    loss, gradients = Flux.withgradient(online_model) do model
        first(dqn_loss(model(batch.states), batch.actions, targets; weights = batch_weights, delta = config.huber_delta))
    end
    isfinite(loss) || throw(ErrorException("DQN update produced a non-finite loss"))
    all(g -> all(isfinite,g), Flux.trainables(gradients[1])) ||
        throw(ErrorException("DQN update produced a non-finite gradient"))
    Flux.update!(optimizer_state, online_model, gradients[1])
    _, errors = dqn_loss(online_model(batch.states), batch.actions, targets; weights = batch_weights, delta = config.huber_delta)
    return loss, errors
end

function c51_expected_values(probabilities, support)
    ndims(probabilities) == 3 || throw(DimensionMismatch(
        "probabilities must have shape (atoms, actions, batch)",
    ))
    length(support) == size(probabilities, 1) || throw(DimensionMismatch(
        "support must match the atom dimension",
    ))
    return dropdims(sum(probabilities .* reshape(support, :, 1, 1); dims = 1); dims = 1)
end

"""
    c51_projection(next_probabilities, rewards, terminated, support; discount=0.99, n_steps=...)

Project onto an increasing, uniformly spaced support using the actual
adjacent representable atoms. Terminal and zero-discount transitions are
unit point masses at the clipped reward. Their successor columns are unused.
"""
function c51_projection(
    next_probabilities::AbstractMatrix,
    rewards,
    terminated,
    support;
    discount::Real = 0.99,
    n_steps = ones(Int, length(rewards)),
)
    length(n_steps) == length(rewards) || throw(DimensionMismatch("n_steps must match batch size"))
    all(n -> n isa Integer && !(n isa Bool) && n>0, n_steps) ||
        throw(ArgumentError("n_steps entries must be positive non-Boolean integers"))
    γ = Float64(_probability("discount",discount))
    return _project_distribution(next_probabilities,rewards,terminated,support,γ .^ n_steps)
end

function c51_loss(logits, actions, target_distributions)
    ndims(logits) == 3 || throw(DimensionMismatch("logits must have shape (atoms, actions, batch)"))
    size(target_distributions) == (size(logits, 1), size(logits, 3)) ||
        throw(DimensionMismatch("target distributions must have shape (atoms, batch)"))
    length(actions) == size(logits, 3) || throw(DimensionMismatch("actions must match batch size"))
    batch = size(logits,3)
    batch > 0 || throw(ArgumentError("C51 needs a nonempty batch"))
    ids = _batch_vector(actions)
    all(i -> i isa Integer && !(i isa Bool),ids) || throw(ArgumentError("actions must be integer indices"))
    all(i -> 1 <= i <= size(logits,2),ids) || throw(BoundsError(logits,actions))
    all(x -> isfinite(x) && x>=0,target_distributions) &&
        all(isapprox.(vec(sum(target_distributions;dims=1)),1;atol=1f-4)) ||
        throw(ArgumentError("C51 targets must be normalized nonnegative distributions"))
    selected = logits[:,CartesianIndex.(ids,Base.OneTo(batch))]
    logp = _categorical_logprobs(selected)
    return -sum(_masked_log_product(target_distributions,logp))/batch
end

function discounted_returns(
    rewards;
    discount::Real = 0.99,
    bootstrap::Real = 0.0,
    terminated = falses(length(rewards)),
)
    length(terminated) == length(rewards) || throw(DimensionMismatch("terminated must match rewards"))
    discount = _probability("discount", discount)
    terminal = _episode_flags("terminated", terminated)
    reward_values = map(value -> _finite_float32("rewards", value), rewards)
    returns = zeros(Float32, length(rewards))
    # No terminal or zero-discount transition depends on the supplied bootstrap.
    running = isempty(rewards) || terminal[lastindex(terminal)] || iszero(discount) ?
              0.0f0 : _finite_float32("bootstrap", bootstrap)
    for index in reverse(eachindex(rewards))
        running = terminal[index] || iszero(discount) ? reward_values[index] :
                  reward_values[index] + discount * running
        isfinite(running) || throw(ArgumentError("discounted returns must remain finite in Float32"))
        returns[index] = running
    end
    return returns
end

"""
    n_step_returns(rewards; n=5, discount=0.99, bootstrap=0, terminated=…) -> Vector

Finite-horizon n-step returns.  For each `t`, accumulate up to `n` rewards
with discount `γ`, stopping at episode ends in `terminated`.  If a full
non-terminal window of length `n` is available, add `γ^n · bootstrap` where
`bootstrap` is a scalar or a per-timestep vector (indexed at `t + n`).
"""
function n_step_returns(
    rewards;
    n::Integer = 5,
    discount::Real = 0.99,
    bootstrap = 0.0,
    terminated = falses(length(rewards)),
)
    n = _positive_integer("n", n)
    length(terminated) == length(rewards) || throw(DimensionMismatch("terminated must match rewards"))
    Base.require_one_based_indexing(rewards, terminated)
    reward_values = map(value -> _finite_float32("rewards", value), rewards)
    terminal = _episode_flags("terminated", terminated)
    discount = _probability("discount", discount)
    Tlen = length(rewards)
    boot_is_scalar = bootstrap isa Real
    boot_is_scalar || length(bootstrap) == Tlen ||
        throw(DimensionMismatch("bootstrap must match rewards"))
    !boot_is_scalar && Base.require_one_based_indexing(bootstrap)
    gamma = Float64(discount)
    returns = zeros(Float32, Tlen)
    partials = Float64[]
    @inbounds for t in eachindex(rewards)
        empty!(partials)
        disc = 1.0
        steps = 0
        stopped = false
        for k in 0:(n - 1)
            idx = t + k
            idx > Tlen && break
            _add_reward!(partials, disc * Float64(reward_values[idx]))
            steps += 1
            if terminal[idx]
                stopped = true
                break
            end
            disc *= gamma
        end
        if !stopped && steps == n && !iszero(disc)
            boot_idx = t + n
            if boot_is_scalar || boot_idx <= Tlen
                raw = boot_is_scalar ? bootstrap : bootstrap[boot_idx]
                value = _finite_float32("bootstrap", raw)
                _add_reward!(partials, disc * Float64(value))
            end
        end
        returns[t] = _finite_float32("n-step returns", _reward_total(partials))
    end
    return returns
end

function normalize_advantages(advantages; epsilon::Real = 1.0f-8)
    isempty(advantages) && throw(ArgumentError("advantages cannot be empty"))
    isfinite(epsilon) && epsilon > 0 || throw(ArgumentError("epsilon must be finite and positive"))
    all(isfinite, advantages) || throw(ArgumentError("advantages must be finite"))
    # Remove the large common offset before scaling. Centering scaled absolute
    # values loses adjacent floating-point differences near a large baseline.
    values = float.(advantages)
    lower, upper = extrema(values)
    midpoint = lower / 2 + upper / 2
    shifted = values .- midpoint
    magnitude = maximum(abs, shifted)
    iszero(magnitude) && return zero.(values)
    scaled = shifted ./ magnitude
    centered = scaled .- mean(scaled)
    scale = sqrt(mean(abs2, centered))
    if iszero(scale) || scale <= epsilon / magnitude
        return zero.(values)
    end
    return centered ./ scale
end

"""
    generalized_advantages(rewards, values, next_values, terminated; valid, truncated, ...)

Use independent time-major columns for vector or matrix rollouts. Termination
removes the bootstrap and cuts the trace. Truncation bootstraps but stops
the trace. Invalid slots reset the trace and return zero. When requested,
normalization covers all valid entries without altering the critic targets.
"""
function generalized_advantages(rewards, values, next_values, terminated;
        valid=trues(size(rewards)),truncated=nothing,discount::Real=0.99,
        lambda::Real=0.95,normalize::Bool=true)
    cutoff = truncated === nothing ? falses(size(rewards)) : truncated
    γ = _probability("discount",discount)
    λ = _probability("lambda",lambda)
    return _rollout_gae(rewards,values,next_values,terminated,valid,cutoff,γ,λ,normalize,true)
end

include("policy_math.jl")

function action_logprobs(logits::AbstractMatrix, actions)
    return gather_actions(_categorical_logprobs(logits), actions)
end

function categorical_entropy(logits::AbstractMatrix)
    log_probabilities = _categorical_logprobs(logits)
    return vec(-sum(_masked_log_product(exp.(log_probabilities),log_probabilities);dims=1))
end

function reinforce_loss(logits, actions, returns; entropy_coefficient::Real = 0.0)
    returns = _policy_batch("returns",returns,size(logits,2))
    isfinite(entropy_coefficient) && entropy_coefficient >= 0 ||
        throw(ArgumentError("entropy_coefficient must be finite and nonnegative"))
    return -mean(_masked_log_product(returns,action_logprobs(logits, actions))) -
           entropy_coefficient * mean(categorical_entropy(logits))
end

function actor_critic_loss(
    logits,
    values,
    actions,
    returns,
    advantages;
    value_coefficient::Real = 0.5,
    entropy_coefficient::Real = 0.01,
)
    batch_size = size(logits, 2)
    all(length(input) == batch_size for input in (values, actions, returns, advantages)) ||
        throw(DimensionMismatch("actor-critic inputs must match batch size"))
    value_coefficient >= 0 && isfinite(value_coefficient) || throw(ArgumentError(
        "value_coefficient must be finite and nonnegative",
    ))
    entropy_coefficient >= 0 && isfinite(entropy_coefficient) || throw(ArgumentError(
        "entropy_coefficient must be finite and nonnegative",
    ))
    values = _policy_batch("values",values,batch_size)
    returns = _policy_batch("returns",returns,batch_size)
    advantages = _policy_batch("advantages",advantages,batch_size)
    policy = -mean(_masked_log_product(advantages,action_logprobs(logits, actions)))
    value = 0.5 * mean(abs2, Float64.(values) .- Float64.(returns))
    entropy = mean(categorical_entropy(logits))
    total = policy + (iszero(value_coefficient) ? zero(value) : value_coefficient * value) -
            entropy_coefficient * entropy
    return (loss = total, policy_loss = policy, value_loss = value, entropy = entropy)
end

function ppo_loss(
    new_logits,
    new_values,
    actions,
    old_logprobs,
    old_values,
    returns,
    advantages;
    clip_ratio::Real = 0.2,
    value_clip::Real = 0.2,
    value_coefficient::Real = 0.5,
    entropy_coefficient::Real = 0.01,
)
    batch_size = size(new_logits, 2)
    all(length(input) == batch_size for input in (
        new_values,
        actions,
        old_logprobs,
        old_values,
        returns,
        advantages,
    )) || throw(DimensionMismatch("PPO inputs must match batch size"))
    _clip_threshold(clip_ratio)
    value_clip >= 0 && isfinite(value_clip) || throw(ArgumentError("value_clip must be finite and nonnegative"))
    value_coefficient >= 0 && isfinite(value_coefficient) || throw(ArgumentError(
        "value_coefficient must be finite and nonnegative",
    ))
    entropy_coefficient >= 0 && isfinite(entropy_coefficient) || throw(ArgumentError(
        "entropy_coefficient must be finite and nonnegative",
    ))

    new_values = _policy_batch("new_values",new_values,batch_size)
    old_values = _policy_batch("old_values",old_values,batch_size)
    returns = _policy_batch("returns",returns,batch_size)
    new_logprobs = action_logprobs(new_logits, actions)
    surrogate = _policy_surrogate(new_logprobs,old_logprobs,advantages,clip_ratio)
    policy = -mean(surrogate)
    new_values, old_values, returns = Float64.(new_values), Float64.(old_values), Float64.(returns)
    clipped_values = old_values .+ clamp.(new_values .- old_values, -float(value_clip), float(value_clip))
    value = 0.5 * mean(max.((new_values .- returns) .^ 2, (clipped_values .- returns) .^ 2))
    entropy = mean(categorical_entropy(new_logits))
    kl = approximate_kl(new_logprobs, old_logprobs)
    clip_frac = policy_clip_fraction(new_logprobs, old_logprobs; clip_ratio = clip_ratio)
    total = policy + (iszero(value_coefficient) ? zero(value) : value_coefficient * value) -
            entropy_coefficient * entropy
    return (
        loss = total,
        policy_loss = policy,
        value_loss = value,
        entropy = entropy,
        approximate_kl = kl,
        clip_fraction = clip_frac,
    )
end

"""
    retrace_targets(rewards, selected_q_values, next_state_values, importance_ratios,
                    terminated; truncated=nothing, discount=0.99, lambda=0.95,
                    trace_clip=1.0) -> Vector{Float32}

Retrace targets computed backwards over a rollout. A true termination uses no
bootstrap; a time-limit truncation (`truncated`) still bootstraps from
`next_state_values` but cuts the trace, so the next element (a new episode) is
not chained into it. Values that the masks exclude are never read.
"""
function retrace_targets(
    rewards,
    selected_q_values,
    next_state_values,
    importance_ratios,
    terminated;
    truncated = nothing,
    discount::Real = 0.99,
    lambda::Real = 0.95,
    trace_clip::Real = 1.0,
)
    length(rewards) == length(selected_q_values) == length(next_state_values) ==
        length(importance_ratios) == length(terminated) ||
        throw(DimensionMismatch("Retrace inputs must have equal lengths"))
    discount = _probability("discount", discount)
    lambda = _probability("lambda", lambda)
    trace_clip > 0 || throw(ArgumentError("trace_clip must be positive"))
    all(value -> isfinite(value) && value >= 0, importance_ratios) || throw(ArgumentError(
        "importance ratios must be finite and nonnegative",
    ))
    terminal = _episode_flags("terminated", terminated)
    cut = if truncated === nothing
        falses(length(terminal))
    else
        length(truncated) == length(terminal) ||
            throw(DimensionMismatch("truncated must match rewards"))
        _episode_flags("truncated", truncated)
    end
    reward_values = map(value -> _finite_float32("rewards", value), rewards)
    q_values = vec(selected_q_values)
    next_values = vec(next_state_values)
    ratios = vec(importance_ratios)
    targets = zeros(Float32, length(rewards))
    for index in reverse(eachindex(targets))
        target = reward_values[index]
        # Mask before arithmetic: zero times a NaN/Inf terminal value is NaN.
        if !terminal[index] && !iszero(discount)
            bootstrap = _finite_float32("nonterminal next_state_values", next_values[index])
            if index != lastindex(targets) && !cut[index] && !iszero(lambda)
                coefficient = lambda * min(Float32(trace_clip), Float32(ratios[index+1]))
                next_q = _finite_float32("traced selected_q_values", q_values[index+1])
                bootstrap += coefficient * (targets[index+1] - next_q)
            end
            target += discount * bootstrap
        end
        isfinite(target) || throw(ArgumentError("Retrace targets must remain finite in Float32"))
        targets[index] = target
    end
    return targets
end

function acer_loss(
    logits,
    q_values,
    actions,
    behavior_probabilities,
    retrace_returns;
    average_logits = nothing,
    truncation::Real = 10.0,
    entropy_coefficient::Real = 1.0f-3,
    trust_coefficient::Real = 1.0,
)
    size(logits) == size(q_values) == size(behavior_probabilities) || throw(DimensionMismatch(
        "ACER logits, Q values, and behavior probabilities must have equal shapes",
    ))
    batch_size = size(logits, 2)
    length(actions) == length(retrace_returns) == batch_size || throw(DimensionMismatch(
        "ACER actions and returns must match batch size",
    ))
    truncation > 0 || throw(ArgumentError("truncation must be positive"))
    entropy_coefficient >= 0 && isfinite(entropy_coefficient) || throw(ArgumentError(
        "entropy_coefficient must be finite and nonnegative",
    ))
    trust_coefficient >= 0 && isfinite(trust_coefficient) || throw(ArgumentError(
        "trust_coefficient must be finite and nonnegative",
    ))
    all(behavior_probabilities .> 0) || throw(ArgumentError(
        "behavior probabilities must be positive for every action",
    ))
    all(isapprox.(vec(sum(behavior_probabilities; dims = 1)), 1; atol = 1.0f-4)) ||
        throw(ArgumentError("each behavior distribution must sum to one"))

    retrace_returns = _policy_batch("retrace_returns",retrace_returns,batch_size)
    log_probabilities = _categorical_logprobs(logits)
    probabilities = exp.(log_probabilities)
    selected_logprobs = gather_actions(log_probabilities, actions)
    selected_probabilities = gather_actions(probabilities, actions)
    selected_behavior = gather_actions(behavior_probabilities, actions)
    ratios = selected_probabilities ./ selected_behavior
    state_values = vec(sum(probabilities .* q_values; dims = 1))
    advantages = retrace_returns .- state_values
    # The ACER policy gradient differentiates only log π. The truncated ratio,
    # the bias-correction weights and the expectation's π(a) are coefficients;
    # differentiating them too scales the main term by (1 + log π(a)), which
    # reverses the update for actions with π(a) < 1/e.
    main_weights = Flux.Zygote.dropgrad(min.(Float32(truncation), ratios) .* advantages)
    actor_main = -mean(_masked_log_product(main_weights,selected_logprobs))

    all_ratios = probabilities ./ behavior_probabilities
    correction_weights = max.(0.0f0, 1.0f0 .- truncation ./ all_ratios)
    action_advantages = q_values .- reshape(state_values, 1, :)
    correction_coefficients = Flux.Zygote.dropgrad(correction_weights .* probabilities .* action_advantages)
    actor_correction = -mean(sum(_masked_log_product(correction_coefficients,log_probabilities); dims = 1))
    critic = 0.5f0 * mean(abs2, gather_actions(q_values, actions) .- retrace_returns)
    entropy = mean(categorical_entropy(logits))
    trust = if average_logits === nothing
        zero(eltype(logits))
    else
        size(average_logits) == size(logits) || throw(DimensionMismatch(
            "average logits must match actor logits",
        ))
        average_logprobabilities = _categorical_logprobs(average_logits)
        average_probabilities = exp.(average_logprobabilities)
        mean(sum(_masked_log_product(average_probabilities,average_logprobabilities .- log_probabilities); dims = 1))
    end
    penalty = iszero(trust_coefficient) ? zero(trust) : trust_coefficient*trust
    actor = actor_main + actor_correction + penalty - entropy_coefficient * entropy
    return (loss = actor + critic, actor_loss = actor, critic_loss = critic, entropy = entropy, trust_kl = trust)
end

mutable struct OUNoise{R<:AbstractRNG}
    state::Vector{Float32}
    mean::Vector{Float32}
    theta::Float32
    sigma::Float32
    timestep::Float32
    rng::R
end

function OUNoise(
    dimensions::Integer;
    mean::Real = 0.0,
    theta::Real = 0.15,
    sigma::Real = 0.2,
    timestep::Real = 1.0,
    rng::AbstractRNG = Random.default_rng(),
)
    dimensions = _positive_integer("dimensions", dimensions)
    isfinite(mean) || throw(ArgumentError("mean must be finite"))
    theta >= 0 && isfinite(theta) || throw(ArgumentError("theta must be finite and nonnegative"))
    sigma >= 0 && isfinite(sigma) || throw(ArgumentError("sigma must be finite and nonnegative"))
    timestep > 0 && isfinite(timestep) || throw(ArgumentError("timestep must be finite and positive"))
    mean_vector = fill(Float32(mean), dimensions)
    return OUNoise(copy(mean_vector), mean_vector, Float32(theta), Float32(sigma), Float32(timestep), rng)
end

function reset!(noise::OUNoise)
    noise.state .= noise.mean
    return noise
end

function sample_noise!(noise::OUNoise)
    drift = noise.theta .* (noise.mean .- noise.state) .* noise.timestep
    diffusion = noise.sigma * sqrt(noise.timestep) .* randn(noise.rng, Float32, length(noise.state))
    noise.state .+= drift .+ diffusion
    return copy(noise.state)
end

"""
    ddpg_targets(rewards, terminated, target_q_values; discount=0.99) -> Vector{Float32}

One target per transition. `target_q_values` may be a vector or a critic's
`(1, batch)` output; values at terminal transitions are masked, not multiplied.
"""
function ddpg_targets(rewards, terminated, target_q_values; discount::Real = 0.99)
    length(rewards) == length(terminated) == length(target_q_values) ||
        throw(DimensionMismatch("DDPG target inputs must have equal lengths"))
    discount = _probability("discount", discount)
    terminal = vec(_episode_flags("terminated", terminated))
    reward_values = vec(map(value -> _finite_float32("rewards", value), rewards))
    # Index elementwise: broadcasting a reward vector against a (1, batch)
    # critic output would silently build a batch × batch matrix.
    bootstrap = vec(target_q_values)
    return map(eachindex(reward_values, terminal, bootstrap)) do index
        (terminal[index] || iszero(discount)) && return reward_values[index]
        value = reward_values[index] +
                discount * _finite_float32("nonterminal target_q_values", bootstrap[index])
        isfinite(value) || throw(ArgumentError("DDPG targets must remain finite in Float32"))
        return value
    end
end

function ddpg_actor_loss(actor, critic, states)
    actions = actor(states)
    return -mean(critic(vcat(states, actions)))
end

function ddpg_critic_loss(critic, states, actions, targets; delta::Real = 1.0)
    predictions = vec(critic(vcat(states, actions)))
    length(predictions) == length(targets) || throw(DimensionMismatch("targets must match batch size"))
    return huber_loss(predictions .- targets; delta = delta)
end

function conjugate_gradient(
    linear_operator,
    right_hand_side;
    max_iterations::Integer = 10,
    tolerance::Real = 1.0f-10,
)
    max_iterations = _positive_integer("max_iterations", max_iterations)
    tolerance > 0 || throw(ArgumentError("tolerance must be positive"))
    solution = zero(right_hand_side)
    residual = right_hand_side - linear_operator(solution)
    direction = copy(residual)
    squared_residual = dot(residual, residual)
    isfinite(squared_residual) || throw(ArgumentError("initial residual must be finite"))
    for _ in 1:max_iterations
        product = linear_operator(direction)
        denominator = dot(direction, product)
        denominator > eps(float(abs(denominator))) || break
        step = squared_residual / denominator
        solution = solution + step .* direction
        residual = residual - step .* product
        new_squared_residual = dot(residual, residual)
        new_squared_residual <= tolerance && break
        direction = residual + (new_squared_residual / squared_residual) .* direction
        squared_residual = new_squared_residual
    end
    return solution
end

function backtracking_line_search(
    objective,
    constraint,
    parameters,
    direction;
    maximum_constraint::Real,
    expected_improvement::Real = 0.0,
    backtrack_coefficient::Real = 0.5,
    max_backtracks::Integer = 10,
    acceptance_ratio::Real = 0.1,
)
    maximum_constraint >= 0 || throw(ArgumentError("maximum_constraint must be nonnegative"))
    expected_improvement >= 0 || throw(ArgumentError("expected_improvement must be nonnegative"))
    0 < backtrack_coefficient < 1 || throw(ArgumentError(
        "backtrack_coefficient must be in (0, 1)",
    ))
    max_backtracks = _positive_integer("max_backtracks", max_backtracks)
    acceptance_ratio >= 0 || throw(ArgumentError("acceptance_ratio must be nonnegative"))
    old_objective = objective(parameters)
    for iteration in 0:(max_backtracks-1)
        fraction = backtrack_coefficient^iteration
        candidate = parameters + fraction .* direction
        candidate_objective = objective(candidate)
        candidate_constraint = constraint(candidate)
        actual_improvement = old_objective - candidate_objective
        required = acceptance_ratio * fraction * expected_improvement
        if isfinite(candidate_objective) && isfinite(candidate_constraint) &&
           candidate_constraint <= maximum_constraint && actual_improvement >= required
            return candidate, true, fraction
        end
    end
    return parameters, false, zero(float(backtrack_coefficient))
end

function dpo_loss(
    policy_chosen_logprobs,
    policy_rejected_logprobs,
    reference_chosen_logprobs,
    reference_rejected_logprobs;
    beta::Real = 0.1,
    label_smoothing::Real = 0.0,
)
    lengths = length.((
        policy_chosen_logprobs,
        policy_rejected_logprobs,
        reference_chosen_logprobs,
        reference_rejected_logprobs,
    ))
    all(==(first(lengths)), lengths) || throw(DimensionMismatch("DPO inputs must have equal lengths"))
    first(lengths) > 0 || throw(ArgumentError("DPO inputs cannot be empty"))
    beta > 0 && isfinite(beta) || throw(ArgumentError("beta must be finite and positive"))
    label_smoothing = _probability("label_smoothing", label_smoothing; closed_upper = false)
    chosen, rejected, ref_chosen, ref_rejected = map(
        p -> Float64.(_policy_batch("preference log probabilities",p,first(lengths))),
        (policy_chosen_logprobs,policy_rejected_logprobs,reference_chosen_logprobs,reference_rejected_logprobs),
    )
    logits = _preference_margin.(chosen,rejected,ref_chosen,ref_rejected,Float64(beta))
    positive = -logsigmoid.(logits)
    iszero(label_smoothing) && return mean(positive)
    negative = -logsigmoid.(-logits)
    return mean((1 - label_smoothing) .* positive .+ label_smoothing .* negative)
end

function grpo_advantages(rewards)
    return normalize_advantages(rewards)
end

function grpo_loss(
    new_logprobs,
    old_logprobs,
    reference_logprobs,
    advantages;
    clip_ratio::Real = 0.2,
    kl_coefficient::Real = 0.04,
)
    length(new_logprobs) == length(old_logprobs) == length(reference_logprobs) ==
        length(advantages) || throw(DimensionMismatch("GRPO inputs must have equal lengths"))
    isfinite(kl_coefficient) && kl_coefficient >= 0 ||
        throw(ArgumentError("kl_coefficient must be finite and nonnegative"))
    policy = -mean(_policy_surrogate(new_logprobs,old_logprobs,advantages,clip_ratio))
    iszero(kl_coefficient) && return policy
    return policy + kl_coefficient*approximate_kl(reference_logprobs,new_logprobs)
end

include("ppo_update.jl")
include("continuous.jl")
include("td3.jl")
include("sac.jl")
include("quantile_dqn.jl")
include("offline_rl.jl")
include("rainbow_network.jl")
include("rainbow.jl")
include("iqn.jl")
include("bcq.jl")
include("continuous_ppo.jl")
include("rnd.jl")
include("double_q.jl")
include("sweeping.jl")
include("icm.jl")
include("discrete_actor_critic.jl")
include("imitation.jl")
include("value_decomposition.jl")
include("multiagent_policy.jl")
include("fqf.jl")
include("continuous_offline.jl")
include("vtrace.jl")
include("options.jl")
include("monte_carlo.jl")
include("continuous_cql.jl")
include("maddpg.jl")
include("option_critic.jl")
include("finite_mdp.jl")
include("tree_search.jl")
include("alphazero.jl")
include("shooting.jl")
include("continuous_bcq.jl")
include("continuous_imitation.jl")
include("mbpo.jl")
include("off_policy_evaluation.jl")
include("batch_control.jl")
include("contextual_bandits.jl")
include("policy_search.jl")
include("meta_policy.jl")
include("rl2.jl")
include("recurrent_dqn.jl")
include("recurrent_actor.jl")
include("recurrent_workers.jl")
include("recurrent_stream.jl")
include("recurrent_resume.jl")
include("apex_actor.jl")
include("apex.jl")
include("apex_replay.jl")
include("apex_restore.jl")
include("decision_transformer.jl")
include("true_online.jl")
include("expectile_control.jl")
include("optimistic_model.jl")
include("least_squares.jl")

end # module
