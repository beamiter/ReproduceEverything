module JuliaFunRL

import Flux
using LinearAlgebra: dot
using NNlib: logsoftmax, logsigmoid, softmax
using Random
using Statistics: mean

export GridWorld,
    reset!,
    step!,
    TabularAgent,
    q_values!,
    select_action,
    q_learning_update!,
    sarsa_update!,
    Transition,
    ReplayBuffer,
    PrioritizedReplayBuffer,
    NStepAccumulator,
    prefill!,
    sample_batch,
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
    c51_expected_values,
    c51_projection,
    c51_loss,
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
    ppo_loss,
    retrace_targets,
    acer_loss,
    OUNoise,
    sample_noise!,
    ddpg_targets,
    ddpg_actor_loss,
    ddpg_critic_loss,
    conjugate_gradient,
    backtracking_line_search,
    dpo_loss,
    grpo_advantages,
    grpo_loss

const GRID_ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

function _probability(name::AbstractString, value::Real; closed_upper::Bool = true)
    valid = isfinite(value) && value >= 0 && (closed_upper ? value <= 1 : value < 1)
    interval = closed_upper ? "[0, 1]" : "[0, 1)"
    valid || throw(ArgumentError("$name must be in $interval"))
    return Float32(value)
end

function _positive_integer(name::AbstractString, value::Integer)
    value > 0 || throw(ArgumentError("$name must be positive"))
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
    movement = GRID_ACTIONS[action]
    row = clamp(environment.position[1] + movement[1], 1, environment.size[1])
    column = clamp(environment.position[2] + movement[2], 1, environment.size[2])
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

function q_learning_update!(agent::TabularAgent, state, action::Integer, reward::Real, next_state, terminated::Bool)
    values = q_values!(agent, state)
    checkbounds(values, action)
    target = Float32(reward)
    if !terminated
        target += agent.discount * maximum(q_values!(agent, next_state))
    end
    td_error = target - values[action]
    values[action] += agent.learning_rate * td_error
    return td_error
end

function sarsa_update!(
    agent::TabularAgent,
    state,
    action::Integer,
    reward::Real,
    next_state,
    next_action::Integer,
    terminated::Bool,
)
    values = q_values!(agent, state)
    checkbounds(values, action)
    target = Float32(reward)
    if !terminated
        next_values = q_values!(agent, next_state)
        checkbounds(next_values, next_action)
        target += agent.discount * next_values[next_action]
    end
    td_error = target - values[action]
    values[action] += agent.learning_rate * td_error
    return td_error
end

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
    action > 0 || throw(ArgumentError("action must be positive"))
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

mutable struct PrioritizedReplayBuffer{T,R<:AbstractRNG}
    storage::Vector{T}
    priorities::Vector{Float32}
    capacity::Int
    next_index::Int
    alpha::Float32
    epsilon::Float32
    rng::R
end

function PrioritizedReplayBuffer{T}(
    capacity::Integer;
    alpha::Real = 0.6,
    epsilon::Real = 1.0f-5,
    rng::AbstractRNG = Random.default_rng(),
) where {T}
    capacity = _positive_integer("capacity", capacity)
    alpha >= 0 && isfinite(alpha) || throw(ArgumentError("alpha must be finite and nonnegative"))
    epsilon > 0 && isfinite(epsilon) || throw(ArgumentError("epsilon must be finite and positive"))
    alpha, epsilon = Float32(alpha), Float32(epsilon)
    isfinite(alpha) || throw(ArgumentError("alpha must remain finite in Float32"))
    isfinite(epsilon) && epsilon > 0 || throw(ArgumentError("epsilon must remain finite and positive in Float32"))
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
    default_priority = isempty(buffer.priorities) ? 1.0f0 : maximum(buffer.priorities)
    value = priority === nothing ? default_priority : _replay_priority(priority, buffer.epsilon)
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

function sample_batch(buffer::PrioritizedReplayBuffer, batch_size::Integer; beta::Real = 0.4)
    batch_size = _positive_integer("batch_size", batch_size)
    length(buffer) >= batch_size || throw(ArgumentError("not enough replay samples"))
    beta = _probability("beta", beta)
    isfinite(buffer.alpha) && buffer.alpha >= 0 || throw(ArgumentError("alpha must be finite and nonnegative"))
    all(value -> isfinite(value) && value > 0, buffer.priorities) ||
        throw(ArgumentError("stored priorities must be finite and positive"))
    # Subtract the largest log-priority before exponentiation: even positive
    # finite Float32 priorities can overflow when raised to alpha or summed.
    log_priorities = log.(Float64.(buffer.priorities))
    log_scaled = Float64(buffer.alpha) .* (log_priorities .- maximum(log_priorities))
    scaled = exp.(log_scaled)
    cumulative = cumsum(scaled)
    total = last(cumulative)
    # Build the CDF once, rather than resumming and validating it for every draw.
    last_positive = findlast(>(0), scaled)
    indices = [min(searchsortedlast(cumulative, rand(buffer.rng) * total) + 1,
                   last_positive) for _ in 1:batch_size]
    # Both N and the distribution normalizer cancel when weights are divided
    # by their maximum; working in log space also avoids Inf/Inf here.
    log_weights = -Float64(beta) .* log_scaled[indices]
    weights = exp.(log_weights .- maximum(log_weights))
    return buffer.storage[indices], indices, Float32.(weights)
end

function update_priorities!(buffer::PrioritizedReplayBuffer, indices, td_errors)
    length(indices) == length(td_errors) || throw(DimensionMismatch(
        "indices and td_errors must have equal lengths",
    ))
    updates = map(zip(indices, td_errors)) do (index, error)
        index isa Integer && !(index isa Bool) ||
            throw(ArgumentError("priority indices must be non-Boolean scalar integers"))
        checkbounds(buffer.priorities, index)
        return Int(index), _replay_priority(error, buffer.epsilon)
    end
    # Validate the entire request before committing any changes, including
    # representability after conversion to the buffer's stored priority type.
    for (index, value) in updates
        buffer.priorities[index] = value
    end
    return buffer
end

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
    Flux.loadmodel!(target, source)
    return target
end

function polyak_update!(target, source, tau::Real)
    0 < tau <= 1 || throw(ArgumentError("tau must be in (0, 1]"))
    target_parameters = Flux.trainables(target)
    source_parameters = Flux.trainables(source)
    length(target_parameters) == length(source_parameters) || throw(DimensionMismatch(
        "target and source models have different parameter counts",
    ))
    for (target_parameter, source_parameter) in zip(target_parameters, source_parameters)
        size(target_parameter) == size(source_parameter) || throw(DimensionMismatch(
            "target and source parameter shapes differ",
        ))
        target_parameter .= (1 - tau) .* target_parameter .+ tau .* source_parameter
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

function _huber_mean(losses, normalized_weights)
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
    return _huber_mean(losses, normalized_weights)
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

function _transition_batch(transitions)
    flat = _batch_vector(transitions)
    isempty(flat) && throw(ArgumentError("transition batch cannot be empty"))
    states = reduce(hcat, (transition.state for transition in flat))
    next_states = reduce(hcat, (transition.next_state for transition in flat))
    return (
        states = states,
        actions = [transition.action for transition in flat],
        rewards = Float32[transition.reward for transition in flat],
        next_states = next_states,
        terminated = Float32[transition.terminated for transition in flat],
        n_steps = Int[transition.n_steps for transition in flat],
    )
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
    target_next = target_model(batch.next_states)
    online_next = config.double_q ? online_model(batch.next_states) : nothing
    targets = dqn_targets(
        batch.rewards,
        batch.terminated,
        target_next;
        online_next_values = online_next,
        discount = config.discount,
        n_steps = batch.n_steps,
    )
    loss, gradients = Flux.withgradient(online_model) do model
        first(dqn_loss(model(batch.states), batch.actions, targets; weights = batch_weights, delta = config.huber_delta))
    end
    isfinite(loss) || throw(ErrorException("DQN update produced a non-finite loss"))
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

function c51_projection(
    next_probabilities::AbstractMatrix,
    rewards,
    terminated,
    support;
    discount::Real = 0.99,
    n_steps = ones(Int, length(rewards)),
)
    n_atoms, batch_size = size(next_probabilities)
    n_atoms >= 2 || throw(ArgumentError("C51 requires at least two atoms"))
    length(support) == n_atoms || throw(DimensionMismatch("support must match atom count"))
    length(rewards) == batch_size || throw(DimensionMismatch("rewards must match batch size"))
    length(terminated) == batch_size || throw(DimensionMismatch("terminated must match batch size"))
    length(n_steps) == batch_size || throw(DimensionMismatch("n_steps must match batch size"))
    all(>(0), n_steps) || throw(ArgumentError("n_steps entries must be positive"))
    discount = _probability("discount", discount)
    support_values = Float64.(support)
    all(isfinite, support_values) || throw(ArgumentError("support must remain finite in Float64"))
    all(diff(support_values) .> 0) || throw(ArgumentError("support must be strictly increasing"))
    # Scale by an exact power of two before subtracting support endpoints.
    # Even finite, evenly spaced atoms can span more than floatmax(Float32).
    _, exponent = frexp(maximum(abs, support_values))
    scaled_support = ldexp.(support_values, -exponent)
    delta = scaled_support[2] - scaled_support[1]
    all(isapprox.(diff(scaled_support), delta; rtol = 1.0e-5, atol = 0)) ||
        throw(ArgumentError("support must be uniformly spaced"))
    all(isapprox.(vec(sum(next_probabilities; dims = 1)), 1; atol = 1.0f-4)) ||
        throw(ArgumentError("each next distribution must sum to one"))
    all(value -> isfinite(value) && value >= 0, next_probabilities) || throw(ArgumentError(
        "next probabilities must be finite and nonnegative",
    ))
    reward_values = Float64.(rewards)
    all(isfinite, reward_values) || throw(ArgumentError("rewards must remain finite in Float64"))
    terminal = _episode_flags("terminated", terminated)

    projected = zeros(promote_type(eltype(next_probabilities), Float32), n_atoms, batch_size)
    lower_bound, upper_bound = first(support_values), last(support_values)
    for batch in 1:batch_size, atom in 1:n_atoms
        transformed = reward_values[batch]
        if !terminal[batch] && discount != 0
            transformed += Float64(discount)^n_steps[batch] * support_values[atom]
        end
        transformed = clamp(transformed, lower_bound, upper_bound)
        location = clamp((ldexp(transformed, -exponent) - first(scaled_support)) / delta,
                         0.0, Float64(n_atoms - 1))
        lower = clamp(floor(Int, location) + 1, 1, n_atoms)
        upper = clamp(ceil(Int, location) + 1, 1, n_atoms)
        mass = next_probabilities[atom, batch]
        if lower == upper
            projected[lower, batch] += mass
        else
            projected[lower, batch] += mass * (upper - 1 - location)
            projected[upper, batch] += mass * (location - (lower - 1))
        end
    end
    return projected
end

function c51_loss(logits, actions, target_distributions)
    ndims(logits) == 3 || throw(DimensionMismatch("logits must have shape (atoms, actions, batch)"))
    size(target_distributions) == (size(logits, 1), size(logits, 3)) ||
        throw(DimensionMismatch("target distributions must have shape (atoms, batch)"))
    length(actions) == size(logits, 3) || throw(DimensionMismatch("actions must match batch size"))
    log_probabilities = logsoftmax(logits; dims = 1)
    selected = reduce(hcat, (log_probabilities[:, actions[batch], batch] for batch in axes(logits, 3)))
    return -sum(target_distributions .* selected) / size(logits, 3)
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

function generalized_advantages(
    rewards,
    values,
    next_values,
    terminated;
    truncated = nothing,
    discount::Real = 0.99,
    lambda::Real = 0.95,
    normalize::Bool = true,
)
    length(rewards) == length(values) == length(next_values) == length(terminated) ||
        throw(DimensionMismatch("GAE inputs must have equal lengths"))
    reward_values = map(value -> _finite_float32("rewards", value), rewards)
    state_values = map(value -> _finite_float32("values", value), values)
    terminal = _episode_flags("terminated", terminated)
    trunc_flags = if truncated === nothing
        falses(length(terminated))
    else
        length(truncated) == length(terminated) ||
            throw(DimensionMismatch("truncated must match rewards"))
        _episode_flags("truncated", truncated)
    end
    discount = _probability("discount", discount)
    lambda = _probability("lambda", lambda)
    advantages = zeros(Float32, length(rewards))
    running = 0.0f0
    for index in reverse(eachindex(rewards))
        # True episode end: no value bootstrap.  Time-limit truncation still
        # bootstraps `next_values` but cuts the GAE eligibility trace.
        next_value = terminal[index] || iszero(discount) ? 0.0f0 :
                     _finite_float32("nonterminal next_values", next_values[index])
        delta = reward_values[index] + discount * next_value - state_values[index]
        continuation = terminal[index] || trunc_flags[index] || iszero(discount) || iszero(lambda) ?
                       0.0f0 : discount * lambda * running
        running = delta + continuation
        isfinite(running) || throw(ArgumentError("advantages must remain finite in Float32"))
        advantages[index] = running
    end
    returns = advantages .+ state_values
    all(isfinite, returns) || throw(ArgumentError("returns must remain finite in Float32"))
    return normalize ? normalize_advantages(advantages) : advantages, returns
end

"""
Fraction of target variance explained by predictions:

`1 - Var(y - ŷ) / Var(y)`.

Returns `0` when `y` is (near-)constant so the ratio is undefined.
"""
function explained_variance(y_true, y_pred; epsilon::Real = 1.0f-8)
    length(y_true) == length(y_pred) || throw(DimensionMismatch("y_true and y_pred length mismatch"))
    isempty(y_true) && throw(ArgumentError("y_true cannot be empty"))
    epsilon > 0 || throw(ArgumentError("epsilon must be positive"))
    all(isfinite, y_true) || throw(ArgumentError("y_true must be finite"))
    all(isfinite, y_pred) || throw(ArgumentError("y_pred must be finite"))
    y = Float32.(y_true)
    residual = y .- Float32.(y_pred)
    y_var = mean(abs2, y .- mean(y))
    if !isfinite(y_var) || y_var <= Float32(epsilon)
        return 0.0f0
    end
    return Float32(1) - mean(abs2, residual .- mean(residual)) / y_var
end

"""
    approximate_kl(new_logprobs, old_logprobs) -> Float32

Schulman estimator `E[r − log r − 1]` with `r = exp(new − old)`.  Non-negative
for finite log-probs; used by PPO early-stopping diagnostics.
"""
function approximate_kl(new_logprobs, old_logprobs)
    length(new_logprobs) == length(old_logprobs) ||
        throw(DimensionMismatch("new_logprobs and old_logprobs length mismatch"))
    isempty(new_logprobs) && throw(ArgumentError("logprobs cannot be empty"))
    all(isfinite, new_logprobs) || throw(ArgumentError("new_logprobs must be finite"))
    all(isfinite, old_logprobs) || throw(ArgumentError("old_logprobs must be finite"))
    log_ratio = Float32.(new_logprobs) .- Float32.(old_logprobs)
    ratio = exp.(log_ratio)
    return mean(ratio .- log_ratio .- Float32(1))
end

"""
    policy_clip_fraction(new_logprobs, old_logprobs; clip_ratio=0.2) -> Float32

Fraction of samples whose importance ratio `|r − 1|` exceeds `clip_ratio`.
"""
function policy_clip_fraction(new_logprobs, old_logprobs; clip_ratio::Real = 0.2)
    length(new_logprobs) == length(old_logprobs) ||
        throw(DimensionMismatch("new_logprobs and old_logprobs length mismatch"))
    isempty(new_logprobs) && throw(ArgumentError("logprobs cannot be empty"))
    clip_ratio > 0 || throw(ArgumentError("clip_ratio must be positive"))
    all(isfinite, new_logprobs) || throw(ArgumentError("new_logprobs must be finite"))
    all(isfinite, old_logprobs) || throw(ArgumentError("old_logprobs must be finite"))
    ratio = exp.(Float32.(new_logprobs) .- Float32.(old_logprobs))
    return mean(abs.(ratio .- Float32(1)) .> Float32(clip_ratio))
end

"""
    importance_sampling_ratio(new_logprobs, old_logprobs) -> Vector{Float32}

Per-sample PPO importance ratio `r = exp(new − old)`.  Shared building block
for [`approximate_kl`](@ref) / [`policy_clip_fraction`](@ref).
"""
function importance_sampling_ratio(new_logprobs, old_logprobs)
    length(new_logprobs) == length(old_logprobs) ||
        throw(DimensionMismatch("new_logprobs and old_logprobs length mismatch"))
    isempty(new_logprobs) && throw(ArgumentError("logprobs cannot be empty"))
    all(isfinite, new_logprobs) || throw(ArgumentError("new_logprobs must be finite"))
    all(isfinite, old_logprobs) || throw(ArgumentError("old_logprobs must be finite"))
    return exp.(Float32.(new_logprobs) .- Float32.(old_logprobs))
end

"""
    clipped_importance_ratio(new_logprobs, old_logprobs; clip_ratio=0.2) -> Vector{Float32}

PPO surrogate ratio `clamp(r, 1−ε, 1+ε)` with `r = exp(new − old)`.
"""
function clipped_importance_ratio(
    new_logprobs,
    old_logprobs;
    clip_ratio::Real = 0.2,
)
    clip_ratio > 0 && isfinite(clip_ratio) ||
        throw(ArgumentError("clip_ratio must be finite and positive"))
    ratio = importance_sampling_ratio(new_logprobs, old_logprobs)
    ε = Float32(clip_ratio)
    return clamp.(ratio, Float32(1) - ε, Float32(1) + ε)
end

function action_logprobs(logits::AbstractMatrix, actions)
    return gather_actions(logsoftmax(logits; dims = 1), actions)
end

function categorical_entropy(logits::AbstractMatrix)
    log_probabilities = logsoftmax(logits; dims = 1)
    return vec(-sum(exp.(log_probabilities) .* log_probabilities; dims = 1))
end

function reinforce_loss(logits, actions, returns; entropy_coefficient::Real = 0.0)
    length(returns) == size(logits, 2) || throw(DimensionMismatch("returns must match batch size"))
    entropy_coefficient >= 0 || throw(ArgumentError("entropy_coefficient must be nonnegative"))
    return -mean(action_logprobs(logits, actions) .* returns) -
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
    policy = -mean(action_logprobs(logits, actions) .* advantages)
    value = 0.5f0 * mean(abs2, values .- returns)
    entropy = mean(categorical_entropy(logits))
    total = policy + value_coefficient * value - entropy_coefficient * entropy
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
    clip_ratio > 0 || throw(ArgumentError("clip_ratio must be positive"))
    value_clip >= 0 || throw(ArgumentError("value_clip must be nonnegative"))
    value_coefficient >= 0 && isfinite(value_coefficient) || throw(ArgumentError(
        "value_coefficient must be finite and nonnegative",
    ))
    entropy_coefficient >= 0 && isfinite(entropy_coefficient) || throw(ArgumentError(
        "entropy_coefficient must be finite and nonnegative",
    ))

    new_logprobs = action_logprobs(new_logits, actions)
    log_ratio = new_logprobs .- old_logprobs
    ratio = exp.(log_ratio)
    surrogate = min.(
        ratio .* advantages,
        clamp.(ratio, 1 - clip_ratio, 1 + clip_ratio) .* advantages,
    )
    policy = -mean(surrogate)
    clipped_values = old_values .+ clamp.(new_values .- old_values, -value_clip, value_clip)
    value = 0.5f0 * mean(max.((new_values .- returns) .^ 2, (clipped_values .- returns) .^ 2))
    entropy = mean(categorical_entropy(new_logits))
    kl = approximate_kl(new_logprobs, old_logprobs)
    clip_frac = policy_clip_fraction(new_logprobs, old_logprobs; clip_ratio = clip_ratio)
    total = policy + value_coefficient * value - entropy_coefficient * entropy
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

    log_probabilities = logsoftmax(logits; dims = 1)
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
    actor_main = -mean(main_weights .* selected_logprobs)

    all_ratios = probabilities ./ behavior_probabilities
    correction_weights = max.(0.0f0, 1.0f0 .- truncation ./ all_ratios)
    action_advantages = q_values .- reshape(state_values, 1, :)
    correction_coefficients = Flux.Zygote.dropgrad(correction_weights .* probabilities .* action_advantages)
    actor_correction = -mean(sum(correction_coefficients .* log_probabilities; dims = 1))
    critic = 0.5f0 * mean(abs2, gather_actions(q_values, actions) .- retrace_returns)
    entropy = mean(categorical_entropy(logits))
    trust = if average_logits === nothing
        zero(eltype(logits))
    else
        size(average_logits) == size(logits) || throw(DimensionMismatch(
            "average logits must match actor logits",
        ))
        average_logprobabilities = logsoftmax(average_logits; dims = 1)
        average_probabilities = exp.(average_logprobabilities)
        mean(sum(average_probabilities .* (average_logprobabilities .- log_probabilities); dims = 1))
    end
    actor = actor_main + actor_correction + trust_coefficient * trust - entropy_coefficient * entropy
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
    logits = beta .* (
        (policy_chosen_logprobs .- policy_rejected_logprobs) .-
        (reference_chosen_logprobs .- reference_rejected_logprobs)
    )
    positive = -logsigmoid.(logits)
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
    clip_ratio > 0 || throw(ArgumentError("clip_ratio must be positive"))
    kl_coefficient >= 0 || throw(ArgumentError("kl_coefficient must be nonnegative"))
    log_ratio = new_logprobs .- old_logprobs
    ratio = exp.(log_ratio)
    surrogate = min.(
        ratio .* advantages,
        clamp.(ratio, 1 - clip_ratio, 1 + clip_ratio) .* advantages,
    )
    reference_ratio = reference_logprobs .- new_logprobs
    kl = exp.(reference_ratio) .- reference_ratio .- 1
    return -mean(surrogate) + kl_coefficient * mean(kl)
end

end # module
